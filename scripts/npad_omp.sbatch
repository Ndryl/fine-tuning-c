#!/bin/bash
# npad_omp.sbatch — medição da versão OpenMP no NPAD (Slurm)
#
# Cada tarefa do array roda um nº de passos (100, 200, 300, 400, 500). Dentro
# dela: serial (baseline do speedup) + OpenMP com 1, 2, 4, ... threads.
#
# Uso (na raiz do repositório, com models/ e data/ já gerados):
#   mkdir -p logs && sbatch scripts/npad_omp.sbatch
# Variáveis opcionais (passe com sbatch --export=ALL,VAR=...):
#   STEPS_LIST   passos de cada tarefa do array (padrão "100 200 300 400 500")
#   THREADS_LIST threads testadas (padrão: potências de 2 até o nº de núcleos)
#   B, T         tamanho do batch (padrão 4 e 64, a config tiny)
#   SKIP_SERIAL=1  não roda a serial (se já tiver o baseline)
# Teste rápido antes da rodada grande:
#   sbatch --array=0 --time=00:30:00 --export=ALL,STEPS_LIST=10,THREADS_LIST="1 8" scripts/npad_omp.sbatch
#
# Saída: results/omp/steps<N>/*.csv (tempos por passo) e results/omp/resumo.csv
#
#SBATCH --job-name=ft-omp
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/omp_%A_%a.out

set -u
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
# gcc do sistema (8.5), o mesmo usado pelo OpenMPI da versão MPI
command -v module > /dev/null || source /etc/profile
module purge

read -r -a STEPS_ARR <<< "${STEPS_LIST:-100 200 300 400 500}"
STEPS=${STEPS_ARR[${SLURM_ARRAY_TASK_ID:-0}]:-}
if [ -z "$STEPS" ]; then
    echo "tarefa ${SLURM_ARRAY_TASK_ID:-0} sem passos em STEPS_LIST, nada a fazer"
    exit 0
fi
B=${B:-4}
T=${T:-64}
SEED=1337
# núcleos físicos (sem hyperthreading)
NCORES=${NCORES:-$(lscpu -p=socket,core | grep -v '^#' | sort -u | wc -l)}
if [ -z "${THREADS_LIST:-}" ]; then
    THREADS_LIST=""
    for (( t = 1; t <= NCORES; t *= 2 )); do THREADS_LIST="$THREADS_LIST $t"; done
fi
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}

TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
BIN="bin_$TAG"
OUT="results/omp/steps$STEPS"
mkdir -p logs "$OUT" "$BIN"

echo "nó: $(hostname)  núcleos: $NCORES  $(gcc --version | head -1)"
echo "passos: $STEPS  B=$B T=$T  threads: $THREADS_LIST  bind=$OMP_PROC_BIND places=$OMP_PLACES"

# compila no nó (por causa do -march=native). As tarefas do array dividem o
# diretório, então compila com trava e copia os binários para uma pasta própria.
(
    flock 9
    make -s serial omp tests/test_lora tests/test_gpt2_lora_grad || exit 1
    cp finetune_serial finetune_omp "$BIN/"
) 9> logs/.build.lock || { echo "falha ao compilar"; exit 1; }

# corretude (só na 1ª tarefa): testes 1-3 com o binário OpenMP + curva de referência
if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]; then
    echo "================ corretude (OpenMP, $NCORES threads)"
    OMP_NUM_THREADS=$NCORES BIN="./$BIN/finetune_omp" bash tests/test_correctness.sh
    # consistência: a curva da OpenMP tem que ser idêntica à da serial NO MESMO
    # nó (results/reference_loss.csv foi gerado em outra máquina; com
    # -march=native -ffast-math difere na 6ª casa, então serve só de referência)
    "./$BIN/finetune_serial" --B 4 --T 64 --steps 20 --seed 1337 \
        --csv "logs/ref_serial_$TAG.csv" --quiet > /dev/null
    OMP_NUM_THREADS=$NCORES "./$BIN/finetune_omp" --B 4 --T 64 --steps 20 --seed 1337 \
        --csv "logs/ref_omp_$TAG.csv" --quiet > /dev/null
    if cmp -s <(cut -d, -f1,2 "logs/ref_serial_$TAG.csv") <(cut -d, -f1,2 "logs/ref_omp_$TAG.csv"); then
        echo ">> curva de loss OpenMP ($NCORES threads) == serial, bit a bit (20 passos)"
    else
        echo ">> ERRO: curva de loss OpenMP difere da serial:"
        paste -d' ' <(cut -d, -f1,2 "logs/ref_serial_$TAG.csv") <(cut -d, -f1,2 "logs/ref_omp_$TAG.csv")
    fi
    cut -d, -f1,2 "logs/ref_serial_$TAG.csv" | paste -d, results/reference_loss.csv - | awk -F, '
        NR > 1 { d = $2 - $4; if (d < 0) d = -d; r = d / $2; if (r > m) m = r }
        END { printf ">> serial deste nó x results/reference_loss.csv: maior diferença relativa %.1e\n", m }'
fi

RESUMO=results/omp/resumo.csv
[ -f "$RESUMO" ] || echo "versao,steps,threads,B,T,compute_ms,update_ms,passo_ms,treino_s,wall_s,loss_final,no" > "$RESUMO"

# roda um binário e acrescenta uma linha ao resumo (médias sem o passo 0)
medir() {
    local versao=$1 threads=$2 bin=$3 csv="$OUT/$1_t$2.csv"
    local ini fim
    ini=$(date +%s.%N)
    OMP_NUM_THREADS=$threads "$bin" --B "$B" --T "$T" --steps "$STEPS" --seed "$SEED" \
        --csv "$csv" --quiet > "$OUT/$1_t$2.log" 2>&1 || { echo ">> $versao t=$threads FALHOU"; return; }
    fim=$(date +%s.%N)
    local linha
    linha=$(awk -F, -v v="$versao" -v s="$STEPS" -v th="$threads" -v b="$B" -v t="$T" \
                -v ini="$ini" -v fim="$fim" -v no="$(hostname)" '
        NR > 2 { n++; c += $3; u += $6 }
        { loss = $2 }
        END { printf "%s,%s,%s,%s,%s,%.3f,%.4f,%.3f,%.3f,%.3f,%s,%s",
                     v, s, th, b, t, 1e3*c/n, 1e3*u/n, 1e3*(c+u)/n, c+u, fim-ini, loss, no }' "$csv")
    echo "$linha"
    ( flock 9; echo "$linha" >> "$RESUMO" ) 9> logs/.resumo.lock
}

echo "================ medições ($STEPS passos)"
echo "versao,steps,threads,B,T,compute_ms,update_ms,passo_ms,treino_s,wall_s,loss_final,no"
[ "${SKIP_SERIAL:-0}" = 1 ] || medir serial 1 "./$BIN/finetune_serial"
for th in $THREADS_LIST; do
    medir omp "$th" "./$BIN/finetune_omp"
done

rm -rf "$BIN"
echo "fim: $(date)"
