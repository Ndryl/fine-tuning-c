#!/usr/bin/env bash
# Uso: ./finetune.sh [serial|omp|mpi|cuda|omp_gpu|all] [opções do programa...]
#   ex.: ./finetune.sh serial --steps 20 --csv logs/serial.csv
#        ./finetune.sh omp --model models/gpt2_355M.bin --T 128
#   Opções: --model --data --B --T --steps --lr --rank --seed --csv --threads ...
#   (lista completa: ./finetune_serial --help). Sem opções = config tiny.
# Variaveis: OMP_NUM_THREADS (padrao 8), NP = processos MPI (padrao 4)
#   omp_gpu: OMPGPU_CC (padrao nvc; gcc = teste sem GPU, roda na CPU),
#            GPU_ARCH (ex.: cc70, cc80, cc90; padrao = GPU do no)
#            ex.: GPU_ARCH=cc80 ./finetune.sh omp_gpu --B 8 --T 256

cd "$(dirname "$0")" || exit 1

MODO=${1:-all}
shift $(( $# > 0 ? 1 : 0 ))
ARGS=("$@")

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

run_serial() { rodar serial gcc   ./finetune_serial "${ARGS[@]}"; }
run_omp()    { rodar omp    gcc   ./finetune_omp    "${ARGS[@]}"; }
run_cuda()   { rodar cuda   nvcc  ./finetune_cuda   "${ARGS[@]}"; }
run_omp_gpu() {
    # Rodar na GPU exige uma GPU visível (no NPAD: dentro de um job com --gres=gpu);
    # com OMPGPU_CC=gcc as regiões target rodam na CPU (só para testar a corretude)
    export OMPGPU_CC=${OMPGPU_CC:-nvc}
    if [ "$OMPGPU_CC" = "nvc" ] && command -v nvidia-smi >/dev/null 2>&1 && ! nvidia-smi -L 2>/dev/null | grep -q "^GPU"; then
        echo "================ omp_gpu ================"
        echo ">> nenhuma GPU visivel neste no, pulando omp_gpu"
        pulou+=("omp_gpu"); return
    fi
    rodar omp_gpu "$OMPGPU_CC" ./finetune_omp_gpu "${ARGS[@]}"
}
run_mpi() {
    # Divide as threads OpenMP entre os processos MPI
    local t=$(( OMP_NUM_THREADS / NP )); (( t < 1 )) && t=1
    OMP_NUM_THREADS=$t rodar mpi mpicc \
        mpirun --oversubscribe -np "$NP" -x OMP_NUM_THREADS ./finetune_mpi "${ARGS[@]}"
}

case "$MODO" in
    serial) run_serial ;;
    omp)    run_omp ;;
    mpi)    run_mpi ;;
    cuda)   run_cuda ;;
    omp_gpu) run_omp_gpu ;;
    all)    run_serial; run_omp; run_mpi; run_cuda; run_omp_gpu ;;
    *) echo "Modo invalido: $MODO (use serial|omp|mpi|cuda|omp_gpu|all)"; exit 1 ;;
esac

echo "================ resumo ================"
echo "OK:     ${ok[*]:--}"
echo "FALHOU: ${falhou[*]:--}"
echo "PULOU:  ${pulou[*]:--}"
[ ${#falhou[@]} -eq 0 ]
