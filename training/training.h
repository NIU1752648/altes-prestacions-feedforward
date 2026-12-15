/*
 *  training.h
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: 31 gen. 2019
 *  Last modified: fall 24 (curs 24-25)
 *  Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Capçaleres de les funcions per entrenar la xarxa neuronal.
 */

#ifndef TRAINING_H
#define TRAINING_H

#include <stddef.h>

#include "../layer/layer.h"

#define EPSILON 1e-15

/*
 * Execució asíncrona (compileu amb -DUSE_ASYNC): tots els kernels i les
 * còpies van a la cua 1. Els kernels d'una mateixa cua s'executen en ordre,
 * de manera que es respecten les dependències entre capes, però la CPU no
 * espera cada kernel: encua el batch sencer i només espera (wait(1)) on ha
 * de llegir dades de la GPU o abans d'alliberar-les.
 * Sense -DUSE_ASYNC, ACC_ASYNC és buit i el codi és la versió síncrona.
 */
#ifdef USE_ASYNC
#define ACC_ASYNC async(1)
#else
#define ACC_ASYNC
#endif

extern int num_layers;
extern layer* lay;
extern int* num_neurons;
extern char** input;
extern float alpha;
extern int debug;
extern float** desired_outputs;
extern int num_training_patterns;

// Datasets contigus, presents a la GPU durant l'entrenament
extern char* X;
extern float* Y;
extern float* Yb;  // sortides desitjades del batch actual [B x num_out]
extern float* Lp;  // FUSE_LOSS: loss de cada patró de l'epoch

// Paràmetres de la xarxa en blocs contigus (initialize.c)
extern float *W_all, *dW_all, *B_all, *dB_all;
extern size_t n_W, n_B, n_B_upd;

void feed_input_batch(const int* ranpat, int start, int B);
void feed_input_rows(const char* set, int start, int B);
void forward_prop_batch(int B);
void compute_loss_batch(int B, float* loss);
void back_prop_batch(int B, int start);
void loss_epoch_sum(int count, float* loss);  // només amb -DFUSE_LOSS
void update_weights(void);

#endif
