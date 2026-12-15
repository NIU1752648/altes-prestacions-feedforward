#!/bin/bash
# Resumeix els logs de gpus.sub: per variant i GPU, mediana del temps de les
# repeticions (sense comptar l'execució amb nsys), encerts i temps total dels
# kernels principals segons nsys.
#
# Ús:  ./summarize.sh logs/V2-gangvec-*

for dir in "$@"; do
    for f in "$dir"/gpus-*.out; do
        [ -f "$f" ] || continue
        tr -d '\000' < "$f" | grep -q "^--- Repetició" || continue  # sense execucions (p. ex. error de compilació)
        echo "===== $(basename "$dir")  ($(grep -m1 '^Opcions de nvc' "$f"))"

        # Temps i encerts de les repeticions (mode "rep"); s'ignoren els de
        # l'execució amb nsys (mode "prof")
        tr -d '\000' < "$f" | awk '
            /^--- Repetició/      { mode = "rep"; gpu = $0; sub(/.*\(/, "", gpu); sub(/\).*/, "", gpu) }
            /^--- Profiling nsys/ { mode = "prof" }
            mode == "rep" && /Total encerts/ { enc[gpu] = enc[gpu] " " $4 }
            mode == "rep" && /Goodbye!/ { t = $2; gsub(/[()]/, "", t); print gpu "\t" t }
            END { for (g in enc) print g "\tENCERTS" enc[g] }
        ' | sort -t$'\t' -k1,1 -k2,2g | awk -F'\t' '
            $2 ~ /^ENCERTS/ { e[$1] = $2; next }
            { v[$1, ++n[$1]] = $2 }
            END {
                for (g in n) {
                    m = n[g]
                    med = (m % 2) ? v[g, (m + 1) / 2] : (v[g, m / 2] + v[g, m / 2 + 1]) / 2
                    printf "  %-28s mediana %.3f s  (n=%d, min %.3f, max %.3f)  %s\n",
                           g, med, m, v[g, 1], v[g, m], e[g]
                }
            }'

        # Kernels (taula cuda_gpu_kern_sum): temps total i crides per kernel.
        # Els nombres porten separador de milers (punt o coma segons el
        # locale) i el nom és training_training_c_<funció>_<línia>.
        tr -d '\000' < "$f" | awk '
            /^--- Profiling nsys/ { gpu = $0; sub(/.*\(/, "", gpu); sub(/\).*/, "", gpu) }
            gpu != "" && $NF ~ /^training_training_c_/ {
                name = $NF; sub(/^training_training_c_/, "", name)
                tot = $2; gsub(/[.,]/, "", tot); calls = $3; gsub(/[.,]/, "", calls)
                printf "  nsys %-24s %-28s %9.1f ms %8d crides\n", gpu, name, tot / 1e6, calls
                sum[gpu] += tot; ncalls[gpu] += calls
            }
            END { for (g in sum) printf "  nsys %-24s %-28s %9.1f ms %8d crides\n", g, "TOTAL", sum[g] / 1e6, ncalls[g] }
        '

        # API CUDA (taula cuda_api_sum): llançaments i sincronitzacions
        tr -d '\000' < "$f" | awk '
            /^--- Profiling nsys/ { gpu = $0; sub(/.*\(/, "", gpu); sub(/\).*/, "", gpu) }
            gpu != "" && ($NF == "cuLaunchKernel" || $NF == "cuStreamSynchronize") {
                tot = $2; gsub(/[.,]/, "", tot); calls = $3; gsub(/[.,]/, "", calls)
                printf "  api  %-24s %-28s %9.1f ms %8d crides\n", gpu, $NF, tot / 1e6, calls
            }
        '
    done
done
