#!/bin/bash
# slurm_cuda.sbatch — compila e roda a versão CUDA no NPAD
#
# Uso (a partir da raiz do projeto, com models/ e data/ já preparados):
#   sbatch slurm_cuda.sbatch
#   sbatch --export=ALL,TF32=1 slurm_cuda.sbatch                 # gemms em TF32
#   sbatch --export=ALL,CONFIGS="4x64 8x256" slurm_cuda.sbatch   # configs BxT do benchmark
#   sbatch --export=ALL,STEPS_LIST="100 500" slurm_cuda.sbatch   # nº de passos de cada execução
#   sbatch --export=ALL,CUDA_MODULE=compilers/nvidia/cuda/11.7 slurm_cuda.sbatch
#
# Partições com GPU no NPAD (escolha com -p, o padrão é a V100):
#   gpu-8-v100  (V100, sm_70)    TF32 não existe aqui
#   gpu-4-a100  (A100, sm_80)    TF32=1 ajuda bastante
#   gpu-4-h200  (H200, sm_90)    TF32=1 ajuda bastante
#   ex.: sbatch -p gpu-4-a100 --export=ALL,TF32=1 slurm_cuda.sbatch
#
#SBATCH --job-name=ft-lora-cuda
#SBATCH --partition=gpu-8-v100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-01:00
#SBATCH --output=slurm-cuda-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" || exit 1

CUDA_MODULE=${CUDA_MODULE:-compilers/nvidia/cuda/12.6}
CONFIGS=${CONFIGS:-"4x64"}                       # B×T (padrão = config tiny da serial)
STEPS_LIST=${STEPS_LIST:-"100 200 300 400 500"}  # uma execução para cada nº de passos
MODEL=${MODEL:-models/gpt2_124M.bin}
CORRECTNESS=${CORRECTNESS:-1}   # 0 pula os testes de corretude

# ---------------------------------------------------------------- ambiente
if command -v module >/dev/null 2>&1; then
    module load "$CUDA_MODULE" 2>/dev/null || echo ">> aviso: 'module load $CUDA_MODULE' falhou; usando o nvcc do PATH"
fi
echo "== nó: $(hostname)   job: ${SLURM_JOB_ID:-local}"
nvidia-smi || { echo "Erro: nenhuma GPU visível (faltou --gres=gpu?)"; exit 1; }
command -v nvcc >/dev/null 2>&1 || { echo "Erro: nvcc não encontrado (ajuste CUDA_MODULE)"; exit 1; }
nvcc --version | tail -n 2

for f in "$MODEL" data/machado_train.bin data/machado_val.bin; do
    [ -f "$f" ] || { echo "Erro: $f não existe (rode scripts/prepare_model.py e prepare_data.py)"; exit 1; }
done
mkdir -p logs results

# ---------------------------------------------------------------- compilação
# compilado aqui dentro para o -arch=native enxergar a GPU do nó
make -s cuda || { echo "Erro: falha ao compilar (CUDA < 11.5? tente CUDA_ARCH=sm_XX)"; exit 1; }

# ---------------------------------------------------------------- corretude
if [ "$CORRECTNESS" = "1" ]; then
    echo "================ testes de corretude ================"
    make -s correctness_cuda || echo ">> ATENÇÃO: algum teste de corretude falhou"

    echo "== consistência com a serial (results/reference_loss.csv, config tiny)"
    ./finetune_cuda --B 4 --T 64 --steps 20 --seed 1337 --csv logs/cuda_reference.csv --quiet >/dev/null
    paste -d, results/reference_loss.csv <(cut -d, -f2 logs/cuda_reference.csv) | awk -F, '
        NR > 1 { d = $2 - $3; if (d < 0) d = -d; r = d / $2; if (r > m) { m = r; s = $1 } }
        END { printf "   maior diferença relativa da loss: %.2e (passo %s)\n", m, s;
              if (m > 1e-2) print "   >> ATENÇÃO: diferença acima de 1e-2" }'
fi

# ---------------------------------------------------------------- benchmark
echo "================ benchmark ================"
# uma execução para cada (config B×T, nº de passos)
for cfg in $CONFIGS; do
    B=${cfg%x*}; T=${cfg#*x}
    for steps in $STEPS_LIST; do
        tag="cuda_B${B}_T${T}_steps${steps}${TF32:+_tf32}"
        echo "== B=$B T=$T steps=$steps ($tag)"
        ./finetune_cuda --model "$MODEL" --B "$B" --T "$T" --steps "$steps" \
            --csv "logs/${tag}.csv" --quiet || echo ">> falhou B=$B T=$T steps=$steps (memória da GPU?)"
    done
done
echo "== CSVs por passo em logs/cuda_*.csv"
