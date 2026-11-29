#!/usr/bin/env bash
# Uso: ./finetune.sh [serial|omp|mpi|cuda|all] [N] [ITER] [SEED]
# Variaveis: OMP_NUM_THREADS (padrao 8), NP = processos MPI (padrao 4)

cd "$(dirname "$0")" || exit 1

MODO=${1:-all}
N=${2:-256}
ITER=${3:-10}
SEED=${4:-15}
ARGS="$N $ITER $SEED"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
NP=${NP:-4}

ok=(); falhou=(); pulou=()

rodar() {
    local modo=$1 compilador=$2; shift 2
    echo "================ $modo ================"
    if ! command -v "$compilador" >/dev/null 2>&1; then
        echo ">> '$compilador' nao encontrado, pulando $modo"
        pulou+=("$modo"); return
    fi
    if ! make -s "$modo"; then
        echo ">> falha ao compilar $modo"
        falhou+=("$modo"); return
    fi
    if "$@"; then ok+=("$modo"); else falhou+=("$modo"); fi
}

run_serial() { rodar serial gcc   ./finetune_serial $ARGS; }
run_omp()    { rodar omp    gcc   ./finetune_omp    $ARGS; }
run_cuda()   { rodar cuda   nvcc  ./finetune_cuda   $ARGS; }
run_mpi() {
    # Divide as threads OpenMP entre os processos MPI
    local t=$(( OMP_NUM_THREADS / NP )); (( t < 1 )) && t=1
    OMP_NUM_THREADS=$t rodar mpi mpicc \
        mpirun --oversubscribe -np "$NP" -x OMP_NUM_THREADS ./finetune_mpi $ARGS
}

case "$MODO" in
    serial) run_serial ;;
    omp)    run_omp ;;
    mpi)    run_mpi ;;
    cuda)   run_cuda ;;
    all)    run_serial; run_omp; run_mpi; run_cuda ;;
    *) echo "Modo invalido: $MODO (use serial|omp|mpi|cuda|all)"; exit 1 ;;
esac

echo "================ resumo ================"
echo "OK:     ${ok[*]:--}"
echo "FALHOU: ${falhou[*]:--}"
echo "PULOU:  ${pulou[*]:--}"
[ ${#falhou[@]} -eq 0 ]
