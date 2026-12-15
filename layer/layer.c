/*
 *  layer.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: fall 21 (curs 21-22)
 *  Last modified: fall 24 (curs 24-25)
 *  Author: Blanca Llauradó,
 *  Modified: Christian Germer
 * 			  Eduardo i Ania (Afegir funció per alliberar la memòria ocupada per la capa. 28-01-25)
 *
 *  Descripció:
 *  Implementació de les funcions auxiliars per la creació de cada capa (layer) de la xarxa neuronal.
 *
 */

#include "layer.h"

#include <stdio.h>
#include <stdlib.h>

/**
 * Versió per batch: actv i z guarden una fila per patró ([rows_fwd x n],
 * índex [b*n + j]); dz i dactv, una fila per patró del batch
 * ([rows_bwd x n]). Pesos, biaixos i gradients mantenen la mida original.
 */
layer create_layer(int number_of_neurons, int number_of_neurons_next_layer,
                   int rows_fwd, int rows_bwd) {
    layer lay;
    lay.num_neu = number_of_neurons;

    lay.actv = malloc((size_t)rows_fwd * number_of_neurons * sizeof(float));
    lay.bias = malloc(number_of_neurons * sizeof(float));
    lay.z = malloc((size_t)rows_fwd * number_of_neurons * sizeof(float));
    lay.dactv = malloc((size_t)rows_bwd * number_of_neurons * sizeof(float));
    lay.dbias = malloc(number_of_neurons * sizeof(float));
    lay.dz = malloc((size_t)rows_bwd * number_of_neurons * sizeof(float));

    lay.out_weights = malloc(number_of_neurons * number_of_neurons_next_layer *
                             sizeof(float));
    lay.dw = malloc(number_of_neurons * number_of_neurons_next_layer *
                    sizeof(float));

    return lay;
}

void free_layer(layer lay) {
    free(lay.actv);
    free(lay.bias);
    free(lay.z);
    free(lay.dactv);
    free(lay.dbias);
    free(lay.dz);
    free(lay.out_weights);
    free(lay.dw);
}
