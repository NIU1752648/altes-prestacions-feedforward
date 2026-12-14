# Tercera Part del Projecte: Paral·lelització amb OpenACC (GPU)

## 1. Objectiu Principal
Accelerar l'entrenament de la xarxa neuronal (FeedForward Neural Network) portant les tasques computacionals intensives a la GPU mitjançant les directives d'alt nivell **OpenACC** en un model de programació heterogeni (**Host CPU / Device GPU**).

---

## 2. Estratègia de Gestió de Dades (Host ↔ Device)
Les transferències de dades pel bus PCIe entre la CPU i la GPU són el principal coll d'ampolla temporal. Cal minimitzar-les:

* **Còpia Inicial de Dades (`enter data`):** Al `main.c` (o en la inicialització), crear les estructures a la GPU i copiar-hi les dades inicials (pesos, biaixos, dataset de training) utilitzant `#pragma acc enter data copyin(...)` o `create(...)`.
* **Declaració de Presència (`present`):** Dins dels fitxers on es fan els còmputs (`training.c`, `layer.c`, etc.), indicar a les directives de bucle que les dades ja resideixen a la memòria de la GPU utilitzant la clàusula `present(...)`.
* **Sincronitzacions Puntuals (`update`):**
  * Si la CPU modifica alguna dada que la GPU necessita, utilitzar `#pragma acc update device(...)`.
  * Si la CPU necessita llegir resultats de la GPU (per exemple, la pèrdua / loss o la validació final), utilitzar `#pragma acc update host(...)`.
* **Alliberament Final (`exit data`):** En finalitzar el programa, alliberar la memòria de la GPU i recuperar el resultat final amb `#pragma acc exit data copyout(...)` o `delete(...)`.

---

## 3. Paral·lelització de Bucles i Kernels de Còmput
Cal identificar i paral·lelitzar els bucles interns de les rutines principals de la xarxa neuronal:

* **Rutines a paral·lelitzar:**
  * `forward_prop()`: Multiplicacions matriu-vector i funcions d'activació.
  * `back_prop()`: Càlcul de gradients i deltes.
  * `update_weights()`: Actualització de matrius de pesos i vectors de biaix.
  * `init_deltas()` / `compute_loss()`.
* **Directives clau:**
  * Utilitzar `#pragma acc parallel loop` o `#pragma acc kernels loop`.
  * Afegir clàusules d'independència (`independent`) i reduccions (`reduction(+:...)`) on hi hagi sumatoris acumulatius.
  * Controlar la jerarquia de fils si cal ajust fi: `gang`, `worker`, `vector`.

---

## 4. Compilació i Execució al Clúster
* **Compilador:** NVIDIA HPC SDK (`nvc` / `nvc++`).
* **Mòdul a carregar:** `module add nvidia-hpc-sdk`.
* **Flags de compilació recomanats:**
  ```bash
  nvc -acc=gpu -ta=tesla -Minfo=accel -Ofast -o exec_acc main.c ... -lm

> **Nota:** El flag `-Minfo=accel` o `-Minfo=all` és fonamental per comprovar quins bucles s'han paral·lelitzat realment i quines còpies implícites s'estan generant.

* **Cua d'execució:** Llançar el treball a la cua de GPU específica de l'entorn de pràctiques (`cuda-ext.q`).

---

## 5. Profiling i Anàlisi de Rendiment

* **Comprovar temps de referència (per a 10 Èpoques):**
  * **Seqüencial a Aolin:** `≈ 4.86 s`
  * **Target amb OpenACC a GPU (RTX 3080 / 5070 / Pro 6000):** `≈ 3.05 s`
* **Profiling amb Nsys / Nvprof:** Executar `nsys profile --stats=true ./exec_acc` per analitzar el temps passat en kernels vs. el temps perdut en transferències PCIe.
* **Verificació de la Precisió:** Assegurar-se que el nombre d'Encerts (*Accuracy*) sigui coherent i similar al de la versió seqüencial / OpenMP.