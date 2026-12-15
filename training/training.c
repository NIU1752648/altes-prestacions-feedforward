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
 *  Versió OpenACC 2 (per batch):
 *  Els pesos no canvien dins d'un batch, així que els B patrons del batch es
 *  processen alhora. Les activacions de cada capa passen a ser matrius
 *  [B x n] (índex [b*n + j]) i els productes matriu-vector de la versió 1
 *  passen a ser productes matriu-matriu. Cada kernel fa B vegades més feina
 *  i se'n llancen B vegades menys: el coll d'ampolla de la versió 1 era el
 *  cost de llançar i sincronitzar uns 330.000 kernels petits.
 *
 *  L'algorisme no canvia: els gradients ja s'acumulaven sobre tot el batch
 *  abans d'update_weights. Només canvia l'ordre d'algunes sumes.
 *
 *  Com a la versió 1, totes les dades són a la GPU des de main.c (enter
 *  data), tots els kernels porten present(...) i s'hi accedeix amb punters
 *  locals.
 */

#include "training.h"

#include <math.h>
#include <stdio.h>

/*
 * Experiment gang/vector (es tria en compilar amb -D; sense cap opció, el
 * compilador decideix com a la V2 base):
 *   -DFWD_VL=<n>       forward: vector_length(n)
 *   -DFWD_GANGS=<g>    forward: num_gangs(g), amb vector_length(FWD_VL)
 *                      (128 si no s'indica)
 *   -DFWD_TILE=<a>,<b> forward: tile(a, b) sobre (b, j) en lloc de
 *                      collapse(2); la suma sobre k passa a seq (els fils
 *                      vector ja es fan servir per al tile)
 *   -DDW_SWAP          dw: collapse sobre (k, j) en lloc de (j, k)
 * Les directives OpenACC fan substitució de macros, així que els valors es
 * poden passar directament a les clàusules.
 */
#if defined(FWD_GANGS) && !defined(FWD_VL)
#define FWD_VL 128
#endif

// Datasets en arrays contigus (vegeu flatten_patterns a main.c).
// X[p*num_neurons[0] + j]: imatge p.  Y[p*num_out + j]: sortida desitjada p.
char* X = NULL;
float* Y = NULL;
// Sortides desitjades del batch actual, [B x num_out] (les omple
// feed_input_batch). Els kernels del batch només indexen Yb, mai Y.
float* Yb = NULL;

/**
 * @brief Carrega el batch a la capa d'entrada (i les seves sortides
 * desitjades a Yb), recollint els patrons en l'ordre de ranpat.
 *
 * @details ranpat és a la GPU (s'hi envia un cop per epoch), així que el
 * gather es fa GPU -> GPU en un sol kernel: un fil per element de
 * actv0[b][j] i un per element de Yb[b][j]. Les dues bucles van dins d'una
 * mateixa regió parallel, per tant és un sol llançament.
 *
 * @param ranpat Ordre dels patrons de l'epoch, present a la GPU.
 * @param start Posició del primer patró del batch dins de ranpat.
 * @param B Patrons del batch.
 **/
void feed_input_batch(const int* ranpat, int start, int B) {
    int n_in = num_neurons[0], n_out = num_neurons[num_layers - 1];
    int np = num_training_patterns;
    float* actv = lay[0].actv;
    const char* x = X;
    const float* y = Y;
    float* yb = Yb;

    #pragma acc parallel ACC_ASYNC present(actv[0:B*n_in], x[0:np*n_in], y[0:np*n_out], \
                                 yb[0:B*n_out], ranpat[0:np])
    {
        #pragma acc loop gang vector collapse(2)
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n_in; j++)
                actv[b * n_in + j] = x[(size_t)ranpat[start + b] * n_in + j];

        #pragma acc loop gang vector collapse(2)
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n_out; j++)
                yb[b * n_out + j] = y[(size_t)ranpat[start + b] * n_out + j];
    }
}

/**
 * @brief Carrega B patrons consecutius d'un conjunt (el de test) a la capa
 * d'entrada, a partir del patró start. Sense gather ni sortides desitjades.
 **/
void feed_input_rows(const char* set, int start, int B) {
    int n_in = num_neurons[0];
    float* actv = lay[0].actv;
    const char* img = set + (size_t)start * n_in;

    #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
        present(actv[0:B*n_in], img[0:B*n_in])
    for (int b = 0; b < B; b++)
        for (int j = 0; j < n_in; j++)
            actv[b * n_in + j] = img[b * n_in + j];
}

/**
 * @brief Propagació endavant dels B patrons de la capa d'entrada.
 *
 * @details Per a cada capa (seqüencial, cada capa necessita l'anterior):
 *     Z = A_prev · Wᵀ + bias,  A = RELU(Z) o Sigmoid(Z) a la sortida.
 * Cada parell (patró b, neurona j) és independent i va a un gang
 * (collapse(2)); el producte escalar sobre k es reparteix entre els fils
 * vector del gang amb una reducció, amb accessos consecutius en k tant a w
 * com a actv_prev. Un llançament per capa i batch (4) en lloc d'un per capa
 * i patró (200).
 *
 * @param B Patrons a propagar (files de les matrius d'activació).
 */
void forward_prop_batch(int B) {
    for (int i = 1; i < num_layers; i++) {
        int n = num_neurons[i], n_prev = num_neurons[i - 1];
        int sortida = (i == num_layers - 1);
        float* w = lay[i - 1].out_weights;
        float* actv_prev = lay[i - 1].actv;
        float* bias = lay[i].bias;
        float* z = lay[i].z;
        float* actv = lay[i].actv;

#define FWD_PRESENT present(w[0:n*n_prev], actv_prev[0:B*n_prev], bias[0:n], \
                            z[0:B*n], actv[0:B*n])
#if defined(FWD_TILE)
        #pragma acc parallel loop ACC_ASYNC tile(FWD_TILE) FWD_PRESENT
#elif defined(FWD_GANGS)
        #pragma acc parallel loop ACC_ASYNC gang collapse(2) num_gangs(FWD_GANGS) \
            vector_length(FWD_VL) FWD_PRESENT
#elif defined(FWD_VL)
        #pragma acc parallel loop ACC_ASYNC gang collapse(2) vector_length(FWD_VL) FWD_PRESENT
#else
        #pragma acc parallel loop ACC_ASYNC gang collapse(2) FWD_PRESENT
#endif
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n; j++) {
                float s = bias[j];
#if defined(FWD_TILE)
                #pragma acc loop seq
#else
                #pragma acc loop vector reduction(+:s)
#endif
                for (int k = 0; k < n_prev; k++)
                    s += w[j * n_prev + k] * actv_prev[b * n_prev + k];
                z[b * n + j] = s;
                if (!sortida)  // Relu Activation Function for Hidden Layers
                    actv[b * n + j] = (s < 0) ? 0 : s;
                else           // Sigmoid Activation Function for Output Layer
                    actv[b * n + j] = 1 / (1 + exp(-s));
            }

        if (debug == 1) {
            // Només en depuració: baixa el primer patró per imprimir-lo
            // (abans cal que la cua hagi acabat el kernel d'aquesta capa)
#ifdef USE_ASYNC
            #pragma acc wait(1)
#endif
            #pragma acc update host(actv[0:n], z[0:n])
            printf("Valors activació capa %d (patró 0 del batch)\n", i);
            for (int j = 0; j < n; j++)
                printf("%f %f ", actv[j], z[j]);
            printf("\n\n");
        }
    }
}

/**
 * @brief Calcula la funció de pèrdua dels B patrons del batch i l'acumula
 * a *loss.
 *
 * @details Entropia Creuada Binària (Binary Cross-Entropy o Log Loss), com
 * a la versió seqüencial. Cada patró b la calcula un fil (10 sortides, en
 * double i arrodonida a float, com abans) i els B valors se sumen amb una
 * reducció.
 *
 * El resultat s'ha de sumar a *loss, que viu a la GPU i només es baixa un
 * cop per epoch. Una reducció normal tornaria el resultat a la CPU (una
 * sincronització per batch), i fer que cada fil sumés amb atomic a *loss
 * serialitzaria el kernel. Per això la regió fa servir un sol gang
 * (num_gangs(1)): la reducció es fa entre els fils vector del gang i la
 * suma final a *loss l'executa el gang un sol cop, tot en un llançament.
 * Amb B = 50 n'hi ha prou amb un gang.
 *
 * Diferència amb la seqüencial: la loss de l'epoch se suma en un altre
 * ordre (per batch, en arbre), així que pot variar en els últims decimals.
 * No afecta l'entrenament, només el valor impres.
 *
 * @param B Patrons del batch.
 * @param loss Acumulador de la loss de l'epoch, present a la GPU.
 */
void compute_loss_batch(int B, float* loss) {
    int n = num_neurons[num_layers - 1];
    float* actv = lay[num_layers - 1].actv;
    float* yb = Yb;

    #pragma acc parallel ACC_ASYNC num_gangs(1) vector_length(128) \
        present(actv[0:B*n], yb[0:B*n], loss[0:1])
    {
        float batch_loss = 0;
        #pragma acc loop vector reduction(+:batch_loss)
        for (int b = 0; b < B; b++) {
            double tmpcost = 0, p;
            for (int j = 0; j < n; j++) {
                float a = actv[b * n + j];
                float y = yb[b * n + j];
                p = a;
                if (a < EPSILON) p = EPSILON;
                else if (a > 1 - EPSILON) p = 1 - EPSILON;
                tmpcost += y * log(p) + (1 - y) * log(1.0 - p);
            }
            batch_loss += (float)(-tmpcost / n);
        }
        loss[0] += batch_loss;
    }
}

/**
 * @brief Calcula la contribució de la capa i al gradient per a tot el batch.
 *
 * @details Quatre kernels:
 *   1. dz[b][j]: a la sortida depèn de l'error (actv - y); a les capes
 *      ocultes, de la derivada de RELU. Un fil per (b, j).
 *   2. dbias[j] = sum_b dz[b][j]. Un fil per neurona j. Va en un kernel a
 *      part: si es fusionés amb el de dw (que fa collapse sobre j i k), tots
 *      els fils k d'una mateixa j escriurien dbias[j] alhora.
 *   3. dw[j][k] = sum_b dz[b][j] * actv_prev[b][k] (dw = dZᵀ · A_prev). Un
 *      fil per pes (collapse(2) sobre j i k); la suma sobre els B patrons
 *      la fa el mateix fil. S'escriu amb "=" (no "+="), així que ja no cal
 *      posar dw i dbias a zero abans de cada batch (init_deltas).
 *   4. dactv_prev[b][k] = sum_j w[j][k] * dz[b][j] (dA_prev = dZ · W), un
 *      fil per (b, k), cada fil escriu un sol element. No cal per a la capa
 *      d'entrada (i == 1).
 * Als kernels 2, 3 i 4 la suma es fa en el mateix ordre que la versió
 * seqüencial (b creixent, j creixent), de manera que els gradients
 * coincideixen amb els de la versió 1.
 */
static void back_prop_layer_batch(int i, int B) {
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
    float* yb = Yb;

    // 1. dz
    if (sortida) {
        #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
            present(dz[0:B*n], actv[0:B*n], yb[0:B*n])
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n; j++) {
                float a = actv[b * n + j];
                dz[b * n + j] = (a - yb[b * n + j]) * a * (1 - a);
            }
    } else {
        #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
            present(dz[0:B*n], z[0:B*n], dactv[0:B*n])
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n; j++)
                dz[b * n + j] = (z[b * n + j] >= 0) ? dactv[b * n + j] : 0;
    }

    // 2. Gradient del biaix
    #pragma acc parallel loop ACC_ASYNC gang vector present(dbias[0:n], dz[0:B*n])
    for (int j = 0; j < n; j++) {
        float s = 0;
        #pragma acc loop seq
        for (int b = 0; b < B; b++)
            s += dz[b * n + j];
        dbias[j] = s;
    }

    // 3. Gradient dels pesos
#if defined(DW_SWAP)
    // Variant: fils consecutius recorren j (lectures de dz consecutives,
    // escriptures de dw separades n_prev posicions)
    #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
        present(dw[0:n*n_prev], dz[0:B*n], actv_prev[0:B*n_prev])
    for (int k = 0; k < n_prev; k++)
        for (int j = 0; j < n; j++) {
#else
    // Fils consecutius recorren k (lectures d'actv_prev i escriptures de dw
    // consecutives)
    #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
        present(dw[0:n*n_prev], dz[0:B*n], actv_prev[0:B*n_prev])
    for (int j = 0; j < n; j++)
        for (int k = 0; k < n_prev; k++) {
#endif
            float s = 0;
            #pragma acc loop seq
            for (int b = 0; b < B; b++)
                s += dz[b * n + j] * actv_prev[b * n_prev + k];
            dw[j * n_prev + k] = s;
        }

    // 4. Error cap enrere
    if (i > 1) {
        #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
            present(dactv_prev[0:B*n_prev], w[0:n*n_prev], dz[0:B*n])
        for (int b = 0; b < B; b++)
            for (int k = 0; k < n_prev; k++) {
                float s = 0;
                #pragma acc loop seq
                for (int j = 0; j < n; j++)
                    s += w[j * n_prev + k] * dz[b * n + j];
                dactv_prev[b * n_prev + k] = s;
            }
    }
}

/**
 * @brief Calcula els gradients (dw, dbias) de tot el batch.
 *
 * @details Recorre les capes de la sortida cap a l'entrada; cada capa
 * necessita el dactv que deixa la següent, per tant aquest bucle és
 * seqüencial i la feina de cada capa es fa a la GPU.
 */
void back_prop_batch(int B) {
    for (int i = num_layers - 1; i > 0; i--)
        back_prop_layer_batch(i, B);
}

/**
 * @brief Actualitza els vectors de pesos (out_weights) i de biax (bias) de cada
 * etapa d'acord amb els càlculs fet a la funció de back_prop i el factor
 * d'aprenentatge alpha
 *
 * @details Tots els elements són independents: un fil per pes (collapse(2))
 * i un fil per biaix. Es manté el comportament original: el biaix de la capa
 * i s'actualitza amb el dbias de la capa i, per i < num_layers - 1 (el de la
 * capa de sortida no s'actualitza mai i el de la capa d'entrada, amb
 * dbias = 0).
 *
 * @see back_prop_batch
 */
void update_weights(void) {
    float a = alpha;
    for (int i = 0; i < num_layers - 1; i++) {
        int n = num_neurons[i], m = num_neurons[i + 1];
        float* w = lay[i].out_weights;
        float* dw = lay[i].dw;
        float* bias = lay[i].bias;
        float* dbias = lay[i].dbias;

        #pragma acc parallel loop ACC_ASYNC collapse(2) present(w[0:n*m], dw[0:n*m])
        for (int j = 0; j < m; j++)
            for (int k = 0; k < n; k++)  // Update Weights
                w[j * n + k] = w[j * n + k] - (a * dw[j * n + k]);

        #pragma acc parallel loop ACC_ASYNC present(bias[0:n], dbias[0:n])
        for (int j = 0; j < n; j++)  // Update Bias
            bias[j] = bias[j] - (a * dbias[j]);
    }
}
