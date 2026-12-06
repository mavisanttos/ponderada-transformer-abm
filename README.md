# Ponderada: um Transformer para o abM

- **Nome:** Maria Vitória dos Santos
- **Matrícula:** A2025.1A.0208

## Sobre a atividade

Implementação, do zero em PyTorch, de um Transformer pequeno (só encoder) para o **abM**: uma sequência de
símbolos com um `M` numa posição sorteada, em que a resposta é o símbolo que está `gap` posições antes do `M`.
O modelo lê a resposta no vetor que sai na posição do `M`.

```
gap = 2:   b a a b M a b a   ->  a   (M na posição 4, resposta na posição 4 - 2 = 2)
           0 1 2 3 4 5 6 7
```

A matrícula define a variante (função `abm.variante`, que usa só os dígitos da matrícula):

| gap | símbolos (k) | semente |
|---|---|---|
| 5 | 3 (`a`, `b`, `c`) | 509602 |

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `abm.py` | Geração dos dados, variante da matrícula, RNN/LSTM de comparação, treino e avaliação (veio pronto, não alterado) |
| `modelo.py` | O Transformer: codificação de posição, atenção com várias cabeças, bloco do encoder e o modelo completo |
| `analise.py` | Ferramentas de análise: regra da maioria, teste de troca, atenção no alvo |
| `ponderada.ipynb` | Notebook com todos os experimentos, executado com a matrícula acima e com as saídas salvas |
| `resultados.json` | Números gerados pela execução do notebook |
| `caderno.pdf` | Caderno da ponderada |
| `testes/` | Testes automáticos (`pytest`) |

## O que foi implementado

Só os trechos marcados com `TODO`, sem mudar nomes, assinaturas, `__init__` nem hiperparâmetros.
Não foram usados `nn.MultiheadAttention`, `nn.TransformerEncoder(Layer)`, `nn.Transformer` nem
`F.scaled_dot_product_attention` (um teste confere isso pela árvore sintática do `modelo.py`).

**`modelo.py`**

- `codificacao_posicional(comprimento, d_modelo)`: codificação senoidal de Vaswani et al. (2017), com
  `PE[pos, 2i] = sin(pos / 10000^(2i/d))` e `PE[pos, 2i+1] = cos(pos / 10000^(2i/d))`, calculada por broadcasting.
- `AtencaoMultiCabeca.forward(x)`: projeções Q, K e V; divisão em cabeças com
  `view(lote, T, n_cabecas, d_cabeca)`; notas `QKᵀ / √d_cabeca`; softmax na última dimensão; média ponderada
  dos valores; junção das cabeças e projeção `Wo`. Devolve a saída e os pesos `(lote, n_cabecas, T, T)`.
- `BlocoEncoder.forward(x)`: pré-normalização com conexões residuais:
  `x = x + atencao(norm1(x))` e `x = x + ff(norm2(x))`.

**`analise.py`**

- `regra_da_maioria(X, k)`: para cada sequência, o símbolo mais frequente, ignorando o `M`; em empate, o menor id.
- `teste_de_troca(modelo, X, p, gap, k)`: em cópias de `X`, troca o símbolo do alvo (`p - gap`) e o de uma
  posição de controle vizinha por `(s + 1) % k`. Mede `segue_troca` (a resposta passa a ser o novo símbolo do
  alvo) e `muda_controle` (a resposta muda em relação à original).

## Como rodar

### Ambiente

```sh
python -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Opcional: o notebook roda em CPU. Para não baixar a versão do PyTorch com CUDA (vários GB), instale antes a
versão só para CPU:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### Testes

```sh
python -m pytest testes -q
```

Resultado esperado: `20 passed`.

### Notebook

Abra o `ponderada.ipynb` e rode todas as células em ordem (*Run All*), ou pela linha de comando:

```sh
python -m jupyter nbconvert --to notebook --execute --inplace ponderada.ipynb
```

A execução leva cerca de 8 minutos em CPU e grava o `resultados.json`. Na mesma máquina, a mesma matrícula
dá os mesmos números; em outra máquina eles podem variar um pouco. Os números do caderno são os do
`resultados.json` entregue.

## Resultados

Números do `resultados.json` (acurácia no conjunto de teste, de 0 a 1). Cada modelo foi treinado uma vez,
com a semente da variante.

| Experimento | Chave no `resultados.json` | Valor |
|---|---|---|
| Acaso (1/k) | `dados.acaso` | 0,3333 |
| Regra da maioria | `dados.regra_maioria_acc` | 0,45 |
| Fração do teste que está no treino | `dados.fracao_teste_no_treino` | 0,0 |
| Transformer completo | `completo.acc` | 1,0 |
| Transformer sem posição | `sem_posicao.acc` | 0,4385 |
| Concordância sem posição × maioria | `sem_posicao.concordancia_com_maioria` | 0,74 |
| Escala da posição 0 / 0,1 / 0,3 / 1 / 3 | `escala` | 0,4385 / 0,4475 / 1,0 / 1,0 / 1,0 |
| M em posições vistas no treino (antes da 11) | `posicoes_nao_vistas.acc_vistas` | 1,0 |
| M em posições não vistas (11 a 15) | `posicoes_nao_vistas.acc_nao_vistas` | 0,3525 |
| Atenção do M no alvo, camada 0 (cabeças 0 e 1) | `atencao_no_alvo` | 0,1383 e 0,1839 |
| Atenção do M no alvo, camada 1 (cabeças 0 e 1) | `atencao_no_alvo` | 0,9185 e 0,9375 |
| Atenção uniforme (1/16) | `atencao_no_alvo.uniforme` | 0,0625 |
| Troca, modelo completo (segue / controle) | `troca.completo` | 1,0 / 0,0 |
| Troca, sem posição (segue / controle) | `troca.sem_posicao` | 0,4615 / 0,234 |

Comparação com RNN e LSTM:

| Modelo | Parâmetros | 16 símbolos | 40 símbolos |
|---|---|---|---|
| Transformer | 17.379 | 1,0 | 1,0 |
| RNN simples | 12.899 | 1,0 | 0,332 |
| LSTM | 16.019 | 1,0 | 1,0 |
| Regra da maioria | – | 0,45 | 0,3935 |

A acurácia por distância entre o alvo e o fim da sequência está em `rnn.<modelo>.por_distancia` e
`longo.<modelo>.por_distancia`. Um valor `null` indica uma faixa sem nenhuma sequência: com 16 símbolos e
gap 5, a distância mínima é 5.

A análise dos resultados está no `caderno.pdf`.

## Entrega

- `modelo.py` e `analise.py` implementados;
- `ponderada.ipynb` executado, com as saídas;
- `resultados.json`;
- `caderno.pdf`;
- este README com nome, matrícula e o comando dos testes.
