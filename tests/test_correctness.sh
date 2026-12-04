#!/usr/bin/env bash
# Testes de corretude 1-3 do CLAUDE.md (+ gradient check do LoRA no GPT-2).
# Rodar antes de qualquer medição:   make correctness
# BIN permite testar outro binário com os mesmos argumentos, ex.:
#   BIN=./finetune_omp bash tests/test_correctness.sh
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=${BIN:-./finetune_serial}
mkdir -p logs
ok=(); falhou=()
reg() { if [ "$2" -eq 0 ]; then ok+=("$1"); echo ">> $1: OK"; else falhou+=("$1"); echo ">> $1: FALHOU"; fi; }

echo "== 1) gradient check do LoRA isolado"
./tests/test_lora; reg "1-lora" $?

echo "== 1b) gradient check do LoRA dentro do GPT-2"
./tests/test_gpt2_lora_grad; reg "1b-gpt2-lora" $?

echo "== 2) com B = 0, loss do passo 0 com LoRA == loss do GPT-2 puro"
$BIN --steps 1 --quiet --csv logs/t2_lora.csv >/dev/null
$BIN --steps 1 --quiet --no-lora --csv logs/t2_base.csv >/dev/null
l1=$(sed -n 2p logs/t2_lora.csv | cut -d, -f2)
l2=$(sed -n 2p logs/t2_base.csv | cut -d, -f2)
echo "   com LoRA: $l1   sem LoRA: $l2"
[ -n "$l1" ] && [ "$l1" = "$l2" ]; reg "2-B-zero" $?

echo "== 3) overfit em 1 batch: loss tem que despencar"
$BIN --overfit --steps 30 --lr 1e-3 --quiet --csv logs/t3_overfit.csv >/dev/null
awk -F, 'NR==2{a=$2} END{b=$2; printf "   passo 0: %s   passo %s: %s\n", a, $1, b; exit !(b < 0.4*a)}' \
    logs/t3_overfit.csv; reg "3-overfit" $?

echo "================ resumo ================"
echo "OK:     ${ok[*]:--}"
echo "FALHOU: ${falhou[*]:--}"
[ ${#falhou[@]} -eq 0 ]
