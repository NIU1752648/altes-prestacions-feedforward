/*
 *  training.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: 31 gen. 2019
 *  Last modified: fall 24 (curs 24-25)
 *  Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funcions per entrenar la xarxa neuronal.
 *
 *  Versió OpenACC 1 (per patró):
 *  Cada funció manté l'estructura original (un patró cada vegada) i els seus
 *  bucles s'executen a la GPU amb "#pragma acc parallel loop". Totes les dades
 *  (pesos, biaixos, activacions, gradients i datasets) ja són a la GPU des de
 *  main.c ("enter data"), de manera que tots els kernels porten "present(...)":
 *  si alguna dada no hi fos, el programa falla en lloc de copiar-la a cada crida.
 *
 *  Dins dels kernels es fan servir punters locals (float *w = lay[i]...) en
 *  lloc d'accedir a lay[i] directament. Així no cal copiar l'estructura lay a
 *  la GPU (només els vectors) i el compilador sap que els punters no se
 *  solapen.
 */

#include "training.h"

#include <math.h>
#include <stdio.h>

// Datasets en arrays contigus (vegeu flatten_patterns a main.c).
// X[p*num_neurons[0] + j]: imatge p.  Y[p*num_out + j]: sortida desitjada p.
char* X = NULL;
float* Y = NULL;

/**
 * @brief Inicialitza la capa inicial de la xarxa (input layer) amb l'entrada
 * que volem reconèixer.
 *
 * @details La imatge ja és a la GPU (set), de manera que la còpia es fa
 * GPU -> GPU i no cal cap transferència pel PCIe.
 *
 * @param set Conjunt de patrons contigu (X o el de test), present a la GPU.
 * @param i Índex del patró dins de set.
 **/
void feed_input(const char* set, int i) {
    int n = num_neurons[0];
    float* actv = lay[0].actv;
    const char* img = set + (size_t)i * n;

    #pragma acc parallel loop present(actv[0:n], img[0:n])
    for (int j = 0; j < n; j++)
        actv[j] = img[j];
}

/**
 * @brief Inicialitza les matrius de variacions de pesos (dw) i els vectors de
 * variació de bias (dbias) de totes les capes.
 *
 * @details Cal fer-ho per cada batch, així es poden acumular les variacions
 * de tots els patrons del batch i aplicar-les en acabar el batch. Cada
 * element és independent: un fil per element.
 **/
void init_deltas() {
    for (int i = 0; i < num_layers - 1; i++) {
        int n = num_neurons[i], m = num_neurons[i + 1];
        float* dbias = lay[i].dbias;
        float* dw = lay[i].dw;

        #pragma acc parallel loop present(dbias[0:n])
        for (int j = 0; j < n; j++)
            dbias[j] = 0.0;

        #pragma acc parallel loop present(dw[0:n*m])
        for (int j = 0; j < m * n; j++)
            dw[j] = 0.0;
    }
}

/**
 * @brief Propagació dels valors de les neurones de l'entrada (valors a la input
 * layer) a la resta de capes de la xarxa fins a obtenir una predicció (sortida)
 *
 * @details Les capes s'han de calcular en ordre (cada capa necessita
 * l'anterior), per tant el bucle sobre i continua a la CPU i llança un kernel
 * per capa. Dins del kernel:
 *   - cada neurona j (independent) va a un gang;
 *   - el producte escalar sobre k es reparteix entre els fils vector del gang
 *     amb una reducció. Els accessos w[j*n_prev + k] són consecutius en k.
 * Després s'aplica RELU (capes ocultes) o Sigmoid (capa de sortida).
 */
void forward_prop() {
    for (int i = 1; i < num_layers; i++) {
        int n = num_neurons[i], n_prev = num_neurons[i - 1];
        int sortida = (i == num_layers - 1);
        float* w = lay[i - 1].out_weights;
        float* actv_prev = lay[i - 1].actv;
        float* bias = lay[i].bias;
        float* z = lay[i].z;
        float* actv = lay[i].actv;

        #pragma acc parallel loop gang \
            present(w[0:n*n_prev], actv_prev[0:n_prev], bias[0:n], z[0:n], actv[0:n])
        for (int j = 0; j < n; j++) {
            float s = bias[j];
            #pragma acc loop vector reduction(+:s)
            for (int k = 0; k < n_prev; k++)
                s += w[j * n_prev + k] * actv_prev[k];
            z[j] = s;
            if (!sortida)  // Relu Activation Function for Hidden Layers
                actv[j] = (s < 0) ? 0 : s;
            else           // Sigmoid Activation Function for Output Layer
                actv[j] = 1 / (1 + exp(-s));
        }

        if (debug == 1) {
            // Només en depuració: baixa la capa per poder-la imprimir
            #pragma acc update host(actv[0:n], z[0:n])
            printf("Valors activació capa %d \n", i);
            for (int j = 0; j < n; j++)
                printf("%f %f ", actv[j], z[j]);
            printf("\n\n");
        }
    }
}

/**
 * @brief Calcula la funció de pèrdua del patró i i l'acumula a *loss.
 *
 * @details Fem servir l'Entropia Creuada Binària (Binary Cross-Entropy o Log
 * Loss), adequada per a classificació amb sigmoide a la sortida.
 *
 * Paral·lelització: la capa de sortida només té 10 neurones, així que el
 * càlcul es fa en un sol fil de la GPU (acc serial). El que importa és que
 * l'acumulador *loss viu a la GPU: així no cal baixar la loss a la CPU per
 * cada patró (19.000 sincronitzacions), sinó un sol cop per epoch. A més,
 * l'acumulació segueix el mateix ordre que la versió seqüencial.
 *
 * @param i Índex del patró (per a Y).
 * @param loss Acumulador de la loss de l'epoch, present a la GPU.
 */
void compute_loss(int i, float* loss) {
    int n = num_neurons[num_layers - 1];
    float* actv = lay[num_layers - 1].actv;
    const float* y = Y + (size_t)i * n;

    #pragma acc serial present(actv[0:n], y[0:n], loss[0:1])
    {
        double tmpcost = 0, p;
        for (int j = 0; j < n; j++) {
            p = actv[j];
            if (actv[j] < EPSILON) p = EPSILON;
            else if (actv[j] > 1 - EPSILON) p = 1 - EPSILON;

            tmpcost += y[j] * log(p) + (1 - y[j]) * log(1.0 - p);
        }
        // Arrodonim a float abans de sumar, com feia la versió original
        loss[0] += (float)(-tmpcost / n);
    }
}

/**
 * @brief Calcula la contribució d'una capa al gradient (es crida per a totes
 * les capes des de back_prop).
 *
 * @details Tres kernels, un per cada càlcul de la capa i:
 *   1. dz i dbias (un fil per neurona j). A la sortida dz depèn de l'error
 *      (actv - y); a les ocultes, de la derivada de RELU.
 *   2. dw[j*n_prev + k] += dz[j] * actv_prev[k]: cada element el modifica un
 *      sol fil, per tant no hi ha conflictes (collapse(2) sobre j i k).
 *   3. Error cap enrere, dactv_prev[k] = sum_j w[j*n_prev + k] * dz[j].
 *      El codi original recorre j per fora i fa "dactv[k] +=": en paral·lel,
 *      diversos fils escriurien el mateix element (condició de carrera).
 *      Girant els bucles, cada fil calcula un sol k i només ell l'escriu.
 *      Fils consecutius llegeixen k consecutius, accessos agrupats.
 *      Per a la capa d'entrada (i == 1) no cal calcular-lo.
 */
static void back_prop_layer(int i, int p) {
    int n = num_neurons[i], n_prev = num_neurons[i - 1];
    int sortida = (i == num_layers - 1);
    float* dz = lay[i].dz;
    float* z = lay[i].z;
    float* actv = lay[i].actv;
    float* dactv = lay[i].dactv;
    float* dbias = lay[i].dbias;
    float* w = lay[i - 1].out_weights;
    float* dw = lay[i - 1].dw;
    float* actv_prev = lay[i - 1].actv;
    float* dactv_prev = lay[i - 1].dactv;
    const float* y = Y + (size_t)p * num_neurons[num_layers - 1];

    // 1. dz i dbias
    if (sortida) {
        #pragma acc parallel loop present(dz[0:n], actv[0:n], dbias[0:n], y[0:n])
        for (int j = 0; j < n; j++) {
            dz[j] = (actv[j] - y[j]) * actv[j] * (1 - actv[j]);
            dbias[j] += dz[j];
        }
    } else {
        #pragma acc parallel loop present(dz[0:n], z[0:n], dactv[0:n], dbias[0:n])
        for (int j = 0; j < n; j++) {
            dz[j] = (z[j] >= 0) ? dactv[j] : 0;
            dbias[j] += dz[j];
        }
    }

    // 2. Gradient dels pesos
    #pragma acc parallel loop collapse(2) \
        present(dw[0:n*n_prev], dz[0:n], actv_prev[0:n_prev])
    for (int j = 0; j < n; j++)
        for (int k = 0; k < n_prev; k++)
            dw[j * n_prev + k] += dz[j] * actv_prev[k];

    // 3. Error cap enrere
    if (i > 1) {
        #pragma acc parallel loop gang vector \
            present(dactv_prev[0:n_prev], w[0:n*n_prev], dz[0:n])
        for (int k = 0; k < n_prev; k++) {
            float s = 0;
            #pragma acc loop seq
            for (int j = 0; j < n; j++)
                s += w[j * n_prev + k] * dz[j];
            dactv_prev[k] = s;
        }
    }
}

/**
 * @brief Calcula el gradient que és necessari aplicar als pesos de les
 * connexions entre neurones per corregir els errors de predicció
 *
 * @details Recorre les capes de la sortida cap a l'entrada; cada capa
 * necessita el dactv que deixa la següent, per tant aquest bucle és
 * seqüencial i la feina de cada capa es fa a la GPU (back_prop_layer).
 * Els gradients (dw, dbias) s'acumulen per a tot el batch.
 */
void back_prop(int p) {
    for (int i = num_layers - 1; i > 0; i--)
        back_prop_layer(i, p);
}

/**
 * @brief Actualitza els vectors de pesos (out_weights) i de biax (bias) de cada
 * etapa d'acord amb els càlculs fet a la funció de back_prop i el factor
 * d'aprenentatge alpha
 *
 * @details Tots els elements són independents: un fil per pes (collapse(2))
 * i un fil per biaix. Es manté el comportament original: el biaix de la capa
 * i s'actualitza amb el dbias de la capa i, per i < num_layers - 1 (el de la
 * capa de sortida no s'actualitza mai).
 *
 * @see back_prop
 */
void update_weights(void) {
    float a = alpha;
    for (int i = 0; i < num_layers - 1; i++) {
        int n = num_neurons[i], m = num_neurons[i + 1];
        float* w = lay[i].out_weights;
        float* dw = lay[i].dw;
        float* bias = lay[i].bias;
        float* dbias = lay[i].dbias;

        #pragma acc parallel loop collapse(2) present(w[0:n*m], dw[0:n*m])
        for (int j = 0; j < m; j++)
            for (int k = 0; k < n; k++)  // Update Weights
                w[j * n + k] = w[j * n + k] - (a * dw[j * n + k]);

        #pragma acc parallel loop present(bias[0:n], dbias[0:n])
        for (int j = 0; j < n; j++)  // Update Bias
            bias[j] = bias[j] - (a * dbias[j]);
    }
}
