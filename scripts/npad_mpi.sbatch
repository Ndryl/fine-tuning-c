#!/bin/bash
# npad_mpi.sbatch — medição da versão híbrida MPI + OpenMP no NPAD (Slurm)
#
# Cada tarefa do array roda um nº de passos (100, 200, 300, 400, 500). Dentro
# dela, várias divisões nós x processos x threads (ver CONFIGS abaixo), para
# comparar com a OpenMP no MESMO nº de núcleos (procs x threads), e uma serial
# curta no mesmo nó como base do speedup (os nós da amd-512 não são idênticos:
# a serial variou de 7,2 a 8,5 s/passo entre nós).
#
# Escalabilidade (ESCALA):
#   forte (padrão): batch GLOBAL fixo = B; cada rank fica com B/P linhas
#                   (P precisa dividir B). Comparável com serial/openmp de batch B.
#   fraca:          batch POR RANK fixo = B; o global cresce com P.
#
# Uso (na raiz do repositório, com models/ e data/ já gerados):
#   mkdir -p logs && sbatch scripts/npad_mpi.sbatch
# Variáveis opcionais (sbatch --export=ALL,VAR=...):
#   STEPS_LIST  passos de cada tarefa do array (padrão "100 200 300 400 500")
#   B, T        batch e sequência (padrão 4 e 64)
#   ESCALA      forte | fraca (padrão forte)
#   CONFIGS     lista "nós:procs:threads" (padrão: gerada a partir dos núcleos)
#   LANCADOR    mpirun | srun (padrão mpirun: o OpenMPI 4.1.8 do NPAD não tem PMI do Slurm)
# Teste rápido antes da rodada grande:
#   sbatch --array=0 --time=00:30:00 --export=ALL,STEPS_LIST=10 scripts/npad_mpi.sbatch
#
# Saída: results/mpi/steps<N>/*.csv (tempos por passo) e results/mpi/resumo.csv
#
#SBATCH --job-name=ft-mpi
#SBATCH --partition=amd-512
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/mpi_%A_%a.out

set -u
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
# gcc do sistema (8.5) + OpenMPI compilado com ele. O openmpi/5.0.10-gnu14
# do NPAD não linka (falta libxpmem no nó).
command -v module > /dev/null || source /etc/profile
module purge
module load libraries/openmpi/4.1.8-gnu8

if ! command -v mpicc > /dev/null; then
    echo "Erro: mpicc não encontrado (carregue o módulo do MPI)"
    exit 1
fi

read -r -a STEPS_ARR <<< "${STEPS_LIST:-100 200 300 400 500}"
STEPS=${STEPS_ARR[${SLURM_ARRAY_TASK_ID:-0}]:-}
if [ -z "$STEPS" ]; then
    echo "tarefa ${SLURM_ARRAY_TASK_ID:-0} sem passos em STEPS_LIST, nada a fazer"
    exit 0
fi
B=${B:-4}
T=${T:-64}
SEED=1337
ESCALA=${ESCALA:-forte}
LANCADOR=${LANCADOR:-mpirun}
NNODES=${SLURM_JOB_NUM_NODES:-1}
# núcleos físicos por nó (sem hyperthreading)
NCORES=${NCORES:-$(lscpu -p=socket,core | grep -v '^#' | sort -u | wc -l)}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}

# padrão (P = 1, 2, 4, ... ranks; na escala forte P <= B e P divide B):
#   1 nó:  P=1 só com o nó cheio (custo do MPI frente à OpenMP pura);
#          P>=2 com 1, 2, 4, ... threads por rank até encher o nó, para
#          comparar com a OpenMP de P*T threads no mesmo nº de núcleos;
#   2 nós: P>=2 (P/2 por nó) com metade e com o nó cheio de threads.
pode_p() { [ "$ESCALA" != forte ] || { [ "$1" -le "$B" ] && [ $(( B % $1 )) -eq 0 ]; }; }
if [ -z "${CONFIGS:-}" ]; then
    CONFIGS="1:1:$NCORES"
    for (( p = 2; p <= NCORES; p *= 2 )); do
        pode_p "$p" || break
        for (( t = 1; t <= NCORES / p; t *= 2 )); do CONFIGS="$CONFIGS 1:$p:$t"; done
    done
    if [ "$NNODES" -ge 2 ]; then
        for (( p = 2; p <= 2 * NCORES; p *= 2 )); do
            pode_p "$p" || break
            tmax=$(( 2 * NCORES / p ))
            CONFIGS="$CONFIGS 2:$p:$(( tmax / 2 )) 2:$p:$tmax"
        done
    fi
fi

TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
BIN="bin_mpi_$TAG"
OUT="results/mpi/steps$STEPS"
mkdir -p logs "$OUT" "$BIN"

echo "nós: $NNODES ($(hostname) ...)  núcleos/nó: $NCORES  $(mpicc --version | head -1)"
echo "passos: $STEPS  B=$B T=$T  escala=$ESCALA  lançador=$LANCADOR"
echo "configs (nós:procs:threads): $CONFIGS"

# compila no nó (por causa do -march=native), com trava entre as tarefas do array
(
    flock 9
    make -s serial mpi tests/test_lora tests/test_gpt2_lora_grad || exit 1
    cp finetune_serial finetune_mpi "$BIN/"
) 9> logs/.build.lock || { echo "falha ao compilar"; exit 1; }

# lancar NÓS PROCS THREADS comando... : roda com PROCS/NÓS ranks por nó
lancar() {
    local n=$1 p=$2 t=$3; shift 3
    export OMP_NUM_THREADS=$t
    if [ "$LANCADOR" = mpirun ]; then
        mpirun -np "$p" --map-by "ppr:$(( p / n )):node:PE=$t" --bind-to core \
            -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES "$@"
    else
        srun --nodes="$n" --ntasks="$p" --ntasks-per-node=$(( p / n )) \
            --cpus-per-task="$t" --cpu-bind=cores "$@"
    fi
}

# corretude (só na 1ª tarefa)
if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]; then
    H=$(( NCORES / 2 ))
    echo "================ corretude (MPI, 2 ranks x $H threads)"
    # testes 1-3 (o script expande $BIN sem aspas, então aceita o lançador na frente)
    if [ "$LANCADOR" = mpirun ]; then
        TBIN="mpirun -np 2 --map-by ppr:2:node:PE=$H --bind-to core -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES ./$BIN/finetune_mpi"
    else
        TBIN="srun --nodes=1 --ntasks=2 --cpus-per-task=$H --cpu-bind=cores ./$BIN/finetune_mpi"
    fi
    OMP_NUM_THREADS=$H BIN="$TBIN" bash tests/test_correctness.sh
fi

RESUMO=results/mpi/resumo.csv
[ -f "$RESUMO" ] || echo "versao,escala,steps,nos,procs,threads,nucleos,B_rank,B_global,T,compute_ms,comm_ms,update_ms,passo_ms,treino_s,wall_s,loss_final,no,tarefa" > "$RESUMO"

# base do speedup: serial com o mesmo B global, 20 passos, NESTE nó (o tempo por
# passo é estável, então 20 passos bastam). Também serve para a consistência:
# 2 ranks com B/2 veem os mesmos tokens que a serial com B, então as curvas de
# loss têm que coincidir a menos de arredondamento (o allreduce muda a ordem das somas).
echo "================ base serial e consistência (20 passos)"
"./$BIN/finetune_serial" --B "$B" --T "$T" --steps 20 --seed "$SEED" \
    --csv "$OUT/base_serial.csv" --quiet > "$OUT/base_serial.log" 2>&1
linha=$(awk -F, -v e="$ESCALA" -v b="$B" -v t="$T" -v no="$(hostname -s)" -v tag="$TAG" '
    NR > 2 { k++; c += $3; u += $6 }
    { loss = $2 }
    END { printf "serial,%s,20,1,1,1,1,%s,%s,%s,%.3f,0.0000,%.4f,%.3f,%.3f,,%s,%s,%s",
                 e, b, b, t, 1e3*c/k, 1e3*u/k, 1e3*(c+u)/k, c+u, loss, no, tag }' "$OUT/base_serial.csv")
echo "$linha"
( flock 9; echo "$linha" >> "$RESUMO" ) 9> logs/.resumo.lock
if pode_p 2 && [ $(( B % 2 )) -eq 0 ]; then
    lancar 1 2 $(( NCORES / 2 )) "./$BIN/finetune_mpi" --B $(( B / 2 )) --T "$T" --steps 20 \
        --seed "$SEED" --csv "$OUT/consist_mpi.csv" --quiet > "$OUT/consist_mpi.log" 2>&1
    paste -d, "$OUT/base_serial.csv" "$OUT/consist_mpi.csv" | awk -F, '
        NR > 1 { d = $2 - $8; if (d < 0) d = -d; r = d / $2; if (r > m) m = r }
        END { printf ">> MPI (2 ranks x B/2) x serial (B) no mesmo nó: maior diferença relativa da loss = %.2e %s\n",
                     m, (m < 1e-3 ? "(OK)" : "(DIFERENTE: investigar)") }'
fi

# roda uma configuração e acrescenta uma linha ao resumo (médias sem o passo 0)
medir() {
    local n=$1 p=$2 t=$3 brank
    if [ "$ESCALA" = forte ]; then brank=$(( B / p )); else brank=$B; fi
    local nome="n${n}_p${p}_t${t}" csv
    csv="$OUT/$nome.csv"
    local ini fim
    ini=$(date +%s.%N)
    lancar "$n" "$p" "$t" "./$BIN/finetune_mpi" --B "$brank" --T "$T" --steps "$STEPS" \
        --seed "$SEED" --csv "$csv" --quiet > "$OUT/$nome.log" 2>&1 \
        || { echo ">> $nome FALHOU (ver $OUT/$nome.log)"; return; }
    fim=$(date +%s.%N)
    local linha
    linha=$(awk -F, -v e="$ESCALA" -v s="$STEPS" -v n="$n" -v p="$p" -v th="$t" -v br="$brank" \
                -v t="$T" -v ini="$ini" -v fim="$fim" -v no="$(hostname -s)" -v tag="$TAG" '
        NR > 2 { k++; c += $3; m += $4; u += $6 }
        { loss = $2 }
        END { printf "mpi,%s,%s,%s,%s,%s,%s,%s,%s,%s,%.3f,%.4f,%.4f,%.3f,%.3f,%.3f,%s,%s,%s",
                     e, s, n, p, th, p*th, br, br*p, t, 1e3*c/k, 1e3*m/k, 1e3*u/k, 1e3*(c+m+u)/k,
                     c+m+u, fim-ini, loss, no, tag }' "$csv")
    echo "$linha"
    ( flock 9; echo "$linha" >> "$RESUMO" ) 9> logs/.resumo.lock
}

echo "================ medições ($STEPS passos)"
for cfg in $CONFIGS; do
    IFS=: read -r n p t <<< "$cfg"
    medir "$n" "$p" "$t"
done

rm -rf "$BIN"
echo "fim: $(date)"
