#!/bin/bash
# experimentos.sh — roda TODAS as medições dos slides e grava tudo num único .out
#
# Uso (no nó de login do NPAD, na raiz do repositório, com models/ e data/ prontos):
#   bash scripts/experimentos.sh            # submete os 3 jobs, que rodam em paralelo:
#                                           #   omp (1 nó), mpi (2 nós), gpu (1 GPU)
#   bash scripts/experimentos.sh omp        # só um deles (omp | mpi | gpu)
# Depois que os jobs terminarem:
#   python3 scripts/graficos.py logs/experimentos_*.out
#
# Saída: logs/experimentos_<modo>_<job>.out (um por job). Além do log legível, o .out tem
# blocos que o graficos.py lê:
#   #INFO chave=valor                     ambiente (nó, CPU, GPU, compilador, ...)
#   #RUN exp=... versao=... chave=valor   início de uma execução
#   step,loss,t_compute,t_comm,t_transfer,t_update   (CSV por passo do binário)
#   val loss inicial / val step N / val loss final / [mpi] desbalanceamento ...
#   #END
#
# Experimentos (exp=):
#   corretude  B=4 T=64, 20 passos, seed 1337: todas as versões (mesma curva de loss)
#   loss       treino longo com validação a cada VAL_EVERY passos
#   omp        serial + OpenMP com 1, 2, 4, ... threads (batch BP)       -> placar
#   mpi_forte  batch GLOBAL BP fixo, P = 1, 2, 4, ... ranks x TPR threads -> escala forte
#   mpi_fraca  batch POR RANK BW fixo, mesmos P                          -> escala fraca
#   gpu        CUDA (e OpenMP-GPU naive/resident, se existirem) com batch BP -> placar e GPU
#   cuda_B     CUDA variando B (throughput)
#
# Variáveis (bash scripts/experimentos.sh com VAR=... na frente; passam para o job):
#   BP=16 T=64 PERF_STEPS=20          config das medições de desempenho
#   BW=4                              batch por rank na escala fraca
#   TPR=16 PMAX=16                    threads por rank e maior nº de ranks do MPI
#   ESPALHAR=1                        P>=2 sempre dividido entre os 2 nós (comunicação pela rede)
#   LOSS_STEPS=500 VAL_EVERY=25 VAL_BATCHES=10   curva de loss
#   GPU_B_LIST="4 8 16 32 64"         batches do throughput CUDA
#   OMP_ETAPAS="testes corretude loss serial omp"   etapas do job omp (remova as que não quiser)
#   OMP_THREADS_LIST="32 64 128"      threads da OpenMP (padrão: 1, 2, 4, ... até o nº de núcleos)
#   NODELIST=r2n49                    força o nó do job omp (mesmo nó da serial = speedup válido)
#   OMP_GPU_BINS="./finetune_omp_gpu_naive:naive ./finetune_omp_gpu_resident:resident"
#                                     binários OpenMP-GPU (pulados se não existirem)
#   CPU_PART=amd-512 GPU_PART=gpu-4-h200 TEMPO_OMP=03:00:00 TEMPO_MPI=03:00:00 TEMPO_GPU=02:00:00
#   CUDA_MODULE=compilers/nvidia/cuda/12.6  MPI_MODULE=libraries/openmpi/4.1.8-gnu8

set -u
MODO=${1:-todos}

# ---------------------------------------------------------------- submissão
# fora de um job: submete a si mesmo com as opções de cada partição
if [ -z "${SLURM_JOB_ID:-}" ] && [ "${PERMITIR_LOCAL:-0}" != 1 ]; then
    cd "$(dirname "$0")/.." || exit 1
    mkdir -p logs
    for f in models/gpt2_124M.bin data/machado_train.bin data/machado_val.bin; do
        [ -f "$f" ] || { echo "Erro: falta $f (rode scripts/prepare_model.py e prepare_data.py)"; exit 1; }
    done
    if [ "$MODO" = omp ] || [ "$MODO" = todos ]; then
        sbatch --job-name=exp-omp --partition="${CPU_PART:-amd-512}" --nodes=1 --exclusive \
            ${NODELIST:+--nodelist=$NODELIST} \
            --time="${TEMPO_OMP:-03:00:00}" --output=logs/experimentos_omp_%j.out \
            --export=ALL "$0" omp
    fi
    if [ "$MODO" = mpi ] || [ "$MODO" = todos ]; then
        sbatch --job-name=exp-mpi --partition="${CPU_PART:-amd-512}" --nodes=2 --exclusive \
            --time="${TEMPO_MPI:-03:00:00}" --output=logs/experimentos_mpi_%j.out \
            --export=ALL "$0" mpi
    fi
    if [ "$MODO" = gpu ] || [ "$MODO" = todos ]; then
        sbatch --job-name=exp-gpu --partition="${GPU_PART:-gpu-4-h200}" --gres=gpu:1 \
            --nodes=1 --ntasks=1 --cpus-per-task=4 --time="${TEMPO_GPU:-02:00:00}" \
            --output=logs/experimentos_gpu_%j.out --export=ALL "$0" gpu
    fi
    exit 0
fi

# ---------------------------------------------------------------- dentro do job
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" || exit 1
command -v module > /dev/null || source /etc/profile 2>/dev/null

BP=${BP:-16}; T=${T:-64}; PERF_STEPS=${PERF_STEPS:-20}; BW=${BW:-4}
TPR=${TPR:-16}; PMAX=${PMAX:-16}; ESPALHAR=${ESPALHAR:-1}; SEED=1337
LOSS_STEPS=${LOSS_STEPS:-500}; VAL_EVERY=${VAL_EVERY:-25}; VAL_BATCHES=${VAL_BATCHES:-10}
GPU_B_LIST=${GPU_B_LIST:-"4 8 16 32 64"}
OMP_GPU_BINS=${OMP_GPU_BINS:-"$PWD/finetune_omp_gpu_naive:naive $PWD/finetune_omp_gpu_resident:resident"}
NNODES=${SLURM_JOB_NUM_NODES:-1}
NCORES=${NCORES:-$(lscpu -p=socket,core | grep -v '^#' | sort -u | wc -l)}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}

JOB=${SLURM_JOB_ID:-local}
RAIZ=$PWD
TMP="$RAIZ/results/experimentos/${MODO}_$JOB"
mkdir -p "$TMP" logs
# cada job compila na sua cópia do código: os 3 rodam ao mesmo tempo e o
# -march=native do nó da GPU geraria binários para outra CPU
WORK="$TMP/src"
mkdir -p "$WORK/results"
cp -r Makefile comum llmc serial openmp mpi cuda tests "$WORK/"
cp results/reference_loss.csv "$WORK/results/" 2>/dev/null
ln -s "$RAIZ/models" "$WORK/models"
ln -s "$RAIZ/data" "$WORK/data"
cd "$WORK" || exit 1

info() { echo "#INFO $1=$2"; }
info modo "$MODO"; info job "$JOB"; info data "$(date -Iseconds)"
info no "$(hostname -s)"; info nos "$NNODES"; info nucleos_por_no "$NCORES"
info cpu "$(lscpu | sed -n 's/^Model name: *//p' | head -1)"
info gcc "$(gcc --version | head -1)"
info modelo "GPT-2 124M"; info T "$T"; info BP "$BP"; info BW "$BW"
info perf_steps "$PERF_STEPS"; info loss_steps "$LOSS_STEPS"; info seed "$SEED"

# rodar EXP VERSAO "chave=valor ..." comando... : executa, imprime o bloco no .out
N_RUN=0
rodar() {
    local exp=$1 versao=$2 meta=$3; shift 3
    N_RUN=$((N_RUN + 1))
    local base="$TMP/${N_RUN}_${exp}_${versao}"
    local ini fim st
    ini=$(date +%s.%N)
    "$@" --csv "$base.csv" --quiet > "$base.log" 2>&1
    st=$?
    fim=$(date +%s.%N)
    echo "#RUN exp=$exp versao=$versao $meta status=$st wall_s=$(awk -v a="$ini" -v b="$fim" 'BEGIN{printf "%.3f", b-a}')"
    [ -f "$base.csv" ] && cat "$base.csv"
    grep -E '^val |^\[[a-z_]+\] (média|desbalanceamento)|GPU:' "$base.log"
    if [ "$st" -ne 0 ]; then echo ">> FALHOU (últimas linhas de $base.log):"; tail -5 "$base.log"; fi
    echo "#END"
}

# ================================================================ CPU (omp e mpi)
if [ "$MODO" = omp ] || [ "$MODO" = mpi ]; then
    module purge 2>/dev/null
    module load "${MPI_MODULE:-libraries/openmpi/4.1.8-gnu8}" 2>/dev/null
    info mpicc "$(mpicc --version 2>/dev/null | head -1)"
    info mpirun "$(mpirun --version 2>/dev/null | head -1)"
    make -s serial omp mpi tests/test_lora tests/test_gpt2_lora_grad || { echo "falha ao compilar"; exit 1; }

    # lança P ranks x TH threads em N nós
    mpi() {
        local n=$1 p=$2 th=$3; shift 3
        OMP_NUM_THREADS=$th mpirun -np "$p" --map-by "ppr:$((p / n)):node:PE=$th" --bind-to core \
            -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES "$@"
    }
    # nº de nós para P ranks x TH threads (vazio = não cabe)
    nos_para() {
        local p=$1 th=$2 n=$(( ($1 * $2 + NCORES - 1) / NCORES ))
        (( n < 1 )) && n=1
        # com ESPALHAR=1 o MPI usa os 2 nós desde P=2: a comunicação passa pela rede
        if [ "$ESPALHAR" = 1 ] && (( p >= 2 && NNODES >= 2 && p % 2 == 0 )); then n=2; fi
        if (( n > NNODES )) || (( p % n != 0 )); then echo ""; else echo "$n"; fi
    }

fi

# ---------------------------------------------------------------- omp: 1 nó
if [ "$MODO" = omp ]; then
    ETAPAS=" ${OMP_ETAPAS:-testes corretude loss serial omp} "
    if [ -z "${OMP_THREADS_LIST:-}" ]; then
        OMP_THREADS_LIST=""
        for (( th = 1; th <= NCORES; th *= 2 )); do OMP_THREADS_LIST="$OMP_THREADS_LIST $th"; done
    fi
    if [[ $ETAPAS == *" testes "* ]]; then
    echo "================ testes de corretude 1-3"
    OMP_NUM_THREADS=$NCORES BIN=./finetune_omp bash tests/test_correctness.sh
    fi

    if [[ $ETAPAS == *" corretude "* ]]; then
    echo "================ corretude: mesma curva de loss (B=4 T=64, 20 passos)"
    C="--B 4 --T 64 --steps 20 --seed $SEED"
    rodar corretude serial "p=1 threads=1 B=4 B_global=4 T=64" ./finetune_serial $C
    OMP_NUM_THREADS=$NCORES rodar corretude omp "p=1 threads=$NCORES B=4 B_global=4 T=64" ./finetune_omp $C
    fi

    if [[ $ETAPAS == *" loss "* ]]; then
    echo "================ curva de loss (OpenMP, $NCORES threads, $LOSS_STEPS passos)"
    OMP_NUM_THREADS=$NCORES rodar loss omp "p=1 threads=$NCORES B=4 B_global=4 T=$T" \
        ./finetune_omp --B 4 --T "$T" --steps "$LOSS_STEPS" --seed "$SEED" \
        --val_batches "$VAL_BATCHES" --val_every "$VAL_EVERY"
    fi

    echo "================ placar CPU: serial e OpenMP (B=$BP, $PERF_STEPS passos)"
    P="--B $BP --T $T --steps $PERF_STEPS --seed $SEED"
    [[ $ETAPAS == *" serial "* ]] && rodar omp serial "p=1 threads=1 B=$BP B_global=$BP T=$T" ./finetune_serial $P
    [[ $ETAPAS == *" omp "* ]] && for th in $OMP_THREADS_LIST; do
        OMP_NUM_THREADS=$th rodar omp omp "p=1 threads=$th B=$BP B_global=$BP T=$T" ./finetune_omp $P
    done
fi

# ---------------------------------------------------------------- mpi: 2 nós
if [ "$MODO" = mpi ]; then
    echo "================ corretude MPI (B global=4, 20 passos; compara com a serial do job omp)"
    for p in 2 4; do
        th=$(( NCORES / p ))
        rodar corretude mpi "p=$p threads=$th B=$((4 / p)) B_global=4 T=64" \
            mpi 1 "$p" "$th" ./finetune_mpi --B $((4 / p)) --T 64 --steps 20 --seed "$SEED"
    done

    echo "================ MPI escala forte (B global=$BP) e fraca (B por rank=$BW), $TPR threads/rank"
    for (( p = 1; p <= PMAX; p *= 2 )); do
        n=$(nos_para "$p" "$TPR")
        [ -n "$n" ] || { echo ">> P=$p x $TPR threads não cabe em $NNODES nós, parando"; break; }
        if (( BP % p == 0 )); then
            rodar mpi_forte mpi "nos=$n p=$p threads=$TPR B=$((BP / p)) B_global=$BP T=$T" \
                mpi "$n" "$p" "$TPR" ./finetune_mpi --B $((BP / p)) --T "$T" --steps "$PERF_STEPS" --seed "$SEED"
        fi
        rodar mpi_fraca mpi "nos=$n p=$p threads=$TPR B=$BW B_global=$((BW * p)) T=$T" \
            mpi "$n" "$p" "$TPR" ./finetune_mpi --B "$BW" --T "$T" --steps "$PERF_STEPS" --seed "$SEED"
    done
fi

# ================================================================ GPU
if [ "$MODO" = gpu ]; then
    module load "${CUDA_MODULE:-compilers/nvidia/cuda/12.6}" 2>/dev/null
    nvidia-smi -L > /dev/null 2>&1 || { echo "Erro: nenhuma GPU visível"; exit 1; }
    info gpu "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
    info nvcc "$(nvcc --version | tail -1)"
    make -s cuda tests/test_lora tests/test_gpt2_lora_grad || { echo "falha ao compilar"; exit 1; }

    echo "================ testes de corretude 1-3 (CUDA)"
    BIN=./finetune_cuda bash tests/test_correctness.sh

    echo "================ corretude e curva de loss"
    rodar corretude cuda "p=1 threads=1 B=4 B_global=4 T=64" \
        ./finetune_cuda --B 4 --T 64 --steps 20 --seed "$SEED"
    rodar loss cuda "p=1 threads=1 B=4 B_global=4 T=$T" \
        ./finetune_cuda --B 4 --T "$T" --steps "$LOSS_STEPS" --seed "$SEED" \
        --val_batches "$VAL_BATCHES" --val_every "$VAL_EVERY"

    echo "================ placar GPU (B=$BP, $PERF_STEPS passos)"
    rodar gpu cuda "p=1 threads=1 B=$BP B_global=$BP T=$T" \
        ./finetune_cuda --B "$BP" --T "$T" --steps "$PERF_STEPS" --seed "$SEED"
    for par in $OMP_GPU_BINS; do
        bin=${par%%:*}; var=${par#*:}
        if [ -x "$bin" ]; then
            rodar gpu "omp_gpu_$var" "p=1 threads=1 B=$BP B_global=$BP T=$T" \
                "$bin" --B "$BP" --T "$T" --steps "$PERF_STEPS" --seed "$SEED"
            rodar corretude "omp_gpu_$var" "p=1 threads=1 B=4 B_global=4 T=64" \
                "$bin" --B 4 --T 64 --steps 20 --seed "$SEED"
        else
            echo ">> $bin não existe: OpenMP-GPU $var pulada"
        fi
    done

    echo "================ throughput CUDA x B"
    for b in $GPU_B_LIST; do
        rodar cuda_B cuda "p=1 threads=1 B=$b B_global=$b T=$T" \
            ./finetune_cuda --B "$b" --T "$T" --steps "$PERF_STEPS" --seed "$SEED"
    done
fi

echo "#INFO fim=$(date -Iseconds)"
