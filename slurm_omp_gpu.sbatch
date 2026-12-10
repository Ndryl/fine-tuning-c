#!/bin/bash
# slurm_omp_gpu.sbatch — compila e roda a versão OpenMP na GPU (target offload) no NPAD
#
# Uso (a partir da raiz do projeto, com models/ e data/ já preparados):
#   sbatch slurm_omp_gpu.sbatch
#   sbatch --export=ALL,CONFIGS="4x64 8x256" slurm_omp_gpu.sbatch   # configs BxT do benchmark
#     (padrão: B = 4, 8, 16, 32, 64 com T = 64, para comparar o efeito do tamanho do batch)
#   sbatch --export=ALL,STEPS_LIST="100 500" slurm_omp_gpu.sbatch   # nº de passos de cada execução
#   sbatch --export=ALL,CORRECTNESS=0 slurm_omp_gpu.sbatch          # só o benchmark
#   sbatch --export=ALL,NVHPC_MODULE=<nome do módulo> slurm_omp_gpu.sbatch
#
# Compilador: nvc do NVIDIA HPC SDK (-mp=gpu). Veja o nome do módulo no NPAD com
#   module --ignore_cache avail 2>&1 | grep nvhpc   (no NPAD: compilers/nvidia/nvhpc/24.11)
#
# Partições com GPU no NPAD (escolha com -p, o padrão é a V100):
#   gpu-8-v100  (V100, cc70)
#   gpu-4-a100  (A100, cc80)
#   gpu-4-h200  (H200, cc90)
#   ex.: sbatch -p gpu-4-a100 slurm_omp_gpu.sbatch
#
#SBATCH --job-name=ft-lora-ompgpu
#SBATCH --partition=gpu-8-v100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-05:00
#SBATCH --output=slurm-ompgpu-%j.out

set -u
export LC_ALL=C   # awk com ponto decimal (em pt_BR ele leria 5.52 como 5)
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" || exit 1

NVHPC_MODULE=${NVHPC_MODULE:-compilers/nvidia/nvhpc/24.11}
CONFIGS=${CONFIGS:-"4x64 8x64 16x64 32x64 64x64"}  # B×T: varia B com T fixo (4x64 = config tiny)
STEPS_LIST=${STEPS_LIST:-"100 200 300 400 500"}  # uma execução para cada nº de passos
MODEL=${MODEL:-models/gpt2_124M.bin}
CORRECTNESS=${CORRECTNESS:-1}   # 0 pula os testes de corretude

# ---------------------------------------------------------------- ambiente
if ! command -v nvc >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
    # --ignore_cache: o cache do Lmod no NPAD está corrompido
    module --ignore_cache load "$NVHPC_MODULE" 2>/dev/null || echo ">> aviso: 'module load $NVHPC_MODULE' falhou"
fi
echo "== nó: $(hostname)   job: ${SLURM_JOB_ID:-local}"
# não dá para confiar no código de saída do nvidia-smi: com um simples aviso
# (ex.: "infoROM is corrupted") ele sai com erro mesmo com a GPU funcionando.
# Por isso a checagem é pela lista de GPUs na saída.
nvidia-smi
nvidia-smi -L 2>/dev/null | grep -q "^GPU" || { echo "Erro: nenhuma GPU visível (faltou --gres=gpu?)"; exit 1; }
command -v nvc >/dev/null 2>&1 || {
    echo "Erro: nvc não encontrado. Rode 'module avail nvhpc' no NPAD e passe o nome com"
    echo "      sbatch --export=ALL,NVHPC_MODULE=<nome> slurm_omp_gpu.sbatch"
    exit 1
}
nvc --version | head -n 2

# Se a região target não puder rodar na GPU, o programa aborta em vez de cair
# silenciosamente na CPU (o que estragaria as medidas)
export OMP_TARGET_OFFLOAD=MANDATORY

for f in "$MODEL" data/machado_train.bin data/machado_val.bin; do
    [ -f "$f" ] || { echo "Erro: $f não existe (rode scripts/prepare_model.py e prepare_data.py)"; exit 1; }
done
mkdir -p logs results

# ---------------------------------------------------------------- compilação
# Apaga binários que possam ter vindo de outra máquina (rsync): compilados com
# outra glibc eles não rodam aqui, e o make não os recompilaria.
rm -rf build/omp_gpu
rm -f finetune_omp_gpu tests/test_lora tests/test_gpt2_lora_grad
# compilado aqui dentro para o nvc enxergar a GPU do nó
make -s omp_gpu || { echo "Erro: falha ao compilar (tente GPU_ARCH=cc70 / cc80 / cc90)"; exit 1; }

# ---------------------------------------------------------------- corretude
if [ "$CORRECTNESS" = "1" ]; then
    echo "================ testes de corretude ================"
    make -s correctness_omp_gpu || echo ">> ATENÇÃO: algum teste de corretude falhou"

    echo "== consistência com a serial (results/reference_loss.csv, config tiny)"
    ./finetune_omp_gpu --B 4 --T 64 --steps 20 --seed 1337 --csv logs/omp_gpu_reference.csv --quiet >/dev/null
    paste -d, results/reference_loss.csv <(cut -d, -f2 logs/omp_gpu_reference.csv) | awk -F, '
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
        tag="omp_gpu_B${B}_T${T}_steps${steps}"
        echo "== B=$B T=$T steps=$steps ($tag)"
        ./finetune_omp_gpu --model "$MODEL" --B "$B" --T "$T" --steps "$steps" \
            --csv "logs/${tag}.csv" --quiet || echo ">> falhou B=$B T=$T steps=$steps (memória da GPU?)"
    done
done
echo "== CSVs por passo em logs/omp_gpu_*.csv"

# ---------------------------------------------------------------- resumo
# uma linha por execução deste job; médias sem o passo 0 (aquecimento)
echo "================ resumo (médias sem o passo 0) ================"
printf "%-36s %5s %5s %6s %10s %12s %10s %11s\n" execucao B T passos "total (s)" "ms/passo" "tokens/s" "loss final"
for cfg in $CONFIGS; do
    B=${cfg%x*}; T=${cfg#*x}
    for steps in $STEPS_LIST; do
        tag="omp_gpu_B${B}_T${T}_steps${steps}"
        f="logs/${tag}.csv"
        [ -f "$f" ] || continue
        awk -F, -v tag="$tag" -v B="$B" -v T="$T" '
            NR > 1 { s = $3 + $4 + $5 + $6; tot += s; if ($1 > 0) { sem0 += s; n++ }; loss = $2 }
            END { if (n == 0) exit;
                  ms = 1e3 * sem0 / n;
                  printf "%-36s %5d %5d %6d %10.2f %12.2f %10.0f %11.4f\n",
                         tag, B, T, n + 1, tot, ms, B * T / (sem0 / n), loss }' "$f"
    done
done
