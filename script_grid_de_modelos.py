"""
Grid search de hiperparâmetros para MLP e CNN no MNIST (Keras/TensorFlow).

Varia automaticamente: otimizador x learning rate x unidades da camada densa x batch size,
para os dois modelos. Cada configuração usa a mesma semente (mesmos pesos iniciais e mesma
ordem de embaralhamento), e os resultados são salvos a cada execução, de modo que o script
pode ser interrompido (Ctrl+C) e retomado depois sem perder nada.

Seleção de hiperparâmetros: feita apenas com a VALIDAÇÃO. O conjunto de TESTE só é usado
no final, uma única vez, para a melhor configuração de cada modelo.
"""
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ======================================================================
# CONFIGURAÇÃO
# ======================================================================
TESTE_RAPIDO = False        # True = grade mínima, poucos dados e 2 épocas (para validar o script)

MODELOS = ["MLP", "CNN"]
OTIMIZADORES = ["SGD", "SGD+momento", "SGD+Nesterov", "Adam"]
LEARNING_RATES = [0.005, 0.01, 0.05]
UNIDADES_DENSAS = [64, 128, 256]
BATCH_SIZES = [64, 128, 256]

EPOCHS = 10
MOMENTO = 0.9                # usado por SGD+momento e SGD+Nesterov
FILTROS = [16, 32]           # CNN: filtros de cada bloco Conv + MaxPool
CAMADAS_OCULTAS_MLP = 2      # MLP: nº de camadas ocultas, cada uma com UNIDADES_DENSAS neurônios
LIMIAR_CONVERGENCIA = 0.97   # "convergiu" = 1ª época com acurácia de validação >= limiar
SEED = 42

N_AMOSTRAS = None
if TESTE_RAPIDO:
    OTIMIZADORES = OTIMIZADORES[:2]
    LEARNING_RATES = LEARNING_RATES[:2]
    UNIDADES_DENSAS = UNIDADES_DENSAS[:2]
    BATCH_SIZES = BATCH_SIZES[:2]
    EPOCHS = 2
    N_AMOSTRAS = 6000

# Configuração de referência para as curvas de aprendizado (valor do meio de cada lista)
UNID_REF = UNIDADES_DENSAS[len(UNIDADES_DENSAS) // 2]
BATCH_REF = BATCH_SIZES[len(BATCH_SIZES) // 2]

PREFIXO = "teste_" if TESTE_RAPIDO else ""
ARQ_CSV = f"{PREFIXO}resultados_grid.csv"
ARQ_HIST = f"{PREFIXO}historicos_grid.json"

CORES = {o: f"C{i}" for i, o in enumerate(OTIMIZADORES)}


# ======================================================================
# DADOS
# ======================================================================
tf.keras.utils.set_random_seed(SEED)

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

X_train = (X_train.astype("float32") / 255.0)[..., np.newaxis]   # (60000, 28, 28, 1)
X_test = (X_test.astype("float32") / 255.0)[..., np.newaxis]     # (10000, 28, 28, 1)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=SEED, stratify=y_train
)

if N_AMOSTRAS:
    X_train, y_train = X_train[:N_AMOSTRAS], y_train[:N_AMOSTRAS]
    X_val, y_val = X_val[:N_AMOSTRAS // 5], y_val[:N_AMOSTRAS // 5]

print("Treinamento:", X_train.shape, "| Validação:", X_val.shape, "| Teste:", X_test.shape)


# ======================================================================
# MODELOS E OTIMIZADORES
# ======================================================================
def construir_mlp(unidades):
    camadas = [
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Flatten(),
    ]
    for _ in range(CAMADAS_OCULTAS_MLP):
        camadas.append(tf.keras.layers.Dense(unidades, activation="relu"))
    camadas.append(tf.keras.layers.Dense(10, activation="softmax"))
    return tf.keras.Sequential(camadas)


def construir_cnn(unidades):
    camadas = [tf.keras.layers.Input(shape=(28, 28, 1))]
    for filtros in FILTROS:
        camadas.append(tf.keras.layers.Conv2D(filtros, (3, 3), activation="relu", padding="same"))
        camadas.append(tf.keras.layers.MaxPooling2D((2, 2)))
    camadas += [
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(unidades, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ]
    return tf.keras.Sequential(camadas)


CONSTRUTORES = {"MLP": construir_mlp, "CNN": construir_cnn}


def criar_otimizador(nome, lr):
    lr = float(lr)
    if nome == "SGD":
        return tf.keras.optimizers.SGD(learning_rate=lr)
    if nome == "SGD+momento":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=MOMENTO)
    if nome == "SGD+Nesterov":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=MOMENTO, nesterov=True)
    if nome == "Adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(f"Otimizador desconhecido: {nome}")


class TempoPorEpoca(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.tempos = []

    def on_epoch_begin(self, epoch, logs=None):
        self._inicio = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.tempos.append(time.time() - self._inicio)


# ======================================================================
# TREINO DE UMA CONFIGURAÇÃO
# ======================================================================
def treinar(nome_modelo, otimizador, lr, unidades, batch):
    """Treina um modelo NOVO com um otimizador NOVO. Devolve (modelo, histórico, tempos)."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)      # mesmos pesos iniciais e mesma ordem dos batches

    modelo = CONSTRUTORES[nome_modelo](int(unidades))
    modelo.compile(
        optimizer=criar_otimizador(otimizador, lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    cronometro = TempoPorEpoca()
    h = modelo.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=int(batch),
        validation_data=(X_val, y_val),
        callbacks=[cronometro, tf.keras.callbacks.TerminateOnNaN()],
        verbose=0,
    )
    historico = {k: [float(v) for v in vs] for k, vs in h.history.items()}
    return modelo, historico, cronometro.tempos


def resumir(historico, tempos):
    """Extrai as métricas de uma execução a partir do histórico."""
    val_acc = historico.get("val_accuracy", [])
    tr_acc = historico.get("accuracy", [])
    val_loss = historico.get("val_loss", [])

    divergiu = (len(val_acc) < EPOCHS) or (not np.isfinite(val_loss[-1]))
    if len(val_acc) == 0:                      # NaN logo na 1ª época: assume chute (10 classes)
        val_acc, tr_acc, val_loss = [0.1], [0.1], [np.nan]

    epoca_limiar = next(
        (i + 1 for i, a in enumerate(val_acc) if a >= LIMIAR_CONVERGENCIA), np.nan
    )
    return {
        "val_acc_final": val_acc[-1],
        "val_acc_max": max(val_acc),
        "val_loss_final": val_loss[-1],
        "train_acc_final": tr_acc[-1],
        "gap_overfit": tr_acc[-1] - val_acc[-1],
        "epoca_limiar": epoca_limiar,
        "tempo_total_s": float(sum(tempos)),
        "tempo_epoca_s": float(np.mean(tempos)) if tempos else np.nan,
        "divergiu": bool(divergiu),
    }


# ======================================================================
# GRID SEARCH (com retomada)
# ======================================================================
def chave(modelo, otimizador, lr, unidades, batch):
    return f"{modelo}|{otimizador}|{lr}|{unidades}|{batch}|{EPOCHS}"


def carregar_estado():
    resultados, historicos = [], {}
    if os.path.exists(ARQ_CSV):
        resultados = pd.read_csv(ARQ_CSV).to_dict("records")
    if os.path.exists(ARQ_HIST):
        with open(ARQ_HIST) as f:
            historicos = json.load(f)
    return resultados, historicos


def salvar_estado(resultados, historicos):
    pd.DataFrame(resultados).to_csv(ARQ_CSV, index=False)
    with open(ARQ_HIST, "w") as f:
        json.dump(historicos, f)


resultados, historicos = carregar_estado()

combinacoes = list(itertools.product(
    MODELOS, OTIMIZADORES, LEARNING_RATES, UNIDADES_DENSAS, BATCH_SIZES
))
pendentes = [c for c in combinacoes if chave(*c) not in historicos]
print(f"\n{len(combinacoes)} configurações no total | {len(pendentes)} pendentes "
      f"(as demais vieram de {ARQ_CSV})\n")

inicio_grid = time.time()
for k, (m, o, lr, u, b) in enumerate(pendentes, start=1):
    modelo, hist, tempos = treinar(m, o, lr, u, b)

    linha = {
        "modelo": m, "otimizador": o, "lr": lr, "unidades": u, "batch": b,
        "epochs": EPOCHS, "params": modelo.count_params(),
    }
    linha.update(resumir(hist, tempos))
    resultados.append(linha)
    historicos[chave(m, o, lr, u, b)] = hist
    salvar_estado(resultados, historicos)

    eta_min = (time.time() - inicio_grid) / k * (len(pendentes) - k) / 60
    print(f"[{k:3d}/{len(pendentes)}] {m} | {o:12s} | lr={lr:<5} | unid={u:<3} | "
          f"batch={b:<3} -> val_acc={linha['val_acc_final']:.4f} "
          f"({linha['tempo_total_s']:.0f}s) | ETA {eta_min:.0f} min")

# Apenas resultados da grade e do nº de épocas atuais (o CSV pode conter execuções antigas)
df = pd.DataFrame(resultados)
df = df[
    (df["epochs"] == EPOCHS)
    & df["modelo"].isin(MODELOS)
    & df["otimizador"].isin(OTIMIZADORES)
    & df["lr"].isin(LEARNING_RATES)
    & df["unidades"].isin(UNIDADES_DENSAS)
    & df["batch"].isin(BATCH_SIZES)
].copy()
if df.empty:
    raise SystemExit("Nenhum resultado para analisar.")

COLUNAS = ["modelo", "otimizador", "lr", "unidades", "batch", "val_acc_final",
           "val_loss_final", "gap_overfit", "epoca_limiar", "tempo_total_s"]

for m in MODELOS:
    sub = df[df["modelo"] == m]
    print(f"\n=== {m}: top 5 por acurácia de validação final ===")
    print(sub.sort_values(["val_acc_final", "tempo_total_s"], ascending=[False, True])
             .head(5)[COLUNAS].round(4).to_string(index=False))
    print(f"{m}: {int(sub['divergiu'].sum())} execuções divergiram (NaN) | "
          f"{int((sub['val_acc_final'] < 0.5).sum())} não aprenderam (val_acc < 50%)")


# ======================================================================
# GRÁFICOS
# ======================================================================
def grafico_curvas(metrica, rotulo, arquivo, log=False):
    """Curvas de validação por época: linhas = modelos, colunas = learning rates."""
    fig, axes = plt.subplots(len(MODELOS), len(LEARNING_RATES),
                             figsize=(5 * len(LEARNING_RATES), 4 * len(MODELOS)),
                             squeeze=False)
    for i, m in enumerate(MODELOS):
        for j, lr in enumerate(LEARNING_RATES):
            ax = axes[i][j]
            for o in OTIMIZADORES:
                h = historicos.get(chave(m, o, lr, UNID_REF, BATCH_REF))
                if h and h.get(metrica):
                    ax.plot(range(1, len(h[metrica]) + 1), h[metrica], label=o, color=CORES[o])
            if log:
                ax.set_yscale("log")
            ax.set_title(f"{m} | lr={lr}")
            ax.set_xlabel("Época")
            ax.set_ylabel(rotulo)
            ax.grid(True)
            if i == 0 and j == 0:
                ax.legend()
    fig.suptitle(f"{rotulo} por época (unidades={UNID_REF}, batch={BATCH_REF})")
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_heatmaps(valor, aggs, arquivo, fmt, cmap, vmin=None, vmax=None):
    """Mapas de calor otimizador x learning rate, um por modelo e por agregação."""
    fig, axes = plt.subplots(len(aggs), len(MODELOS),
                             figsize=(5.8 * len(MODELOS), 4.2 * len(aggs)), squeeze=False)
    for i, (agg, descricao) in enumerate(aggs):
        for j, m in enumerate(MODELOS):
            tabela = (df[df["modelo"] == m]
                      .pivot_table(index="otimizador", columns="lr", values=valor, aggfunc=agg)
                      .reindex(index=OTIMIZADORES, columns=LEARNING_RATES))
            dados = tabela.values.astype(float)
            if np.isnan(dados).all():
                v0, v1 = 0.0, 1.0
            else:
                v0 = np.nanmin(dados) if vmin is None else vmin
                v1 = np.nanmax(dados) if vmax is None else vmax

            ax = axes[i][j]
            im = ax.imshow(dados, cmap=cmap, vmin=v0, vmax=v1, aspect="auto")
            ax.set_xticks(range(len(LEARNING_RATES)))
            ax.set_xticklabels(LEARNING_RATES)
            ax.set_yticks(range(len(OTIMIZADORES)))
            ax.set_yticklabels(OTIMIZADORES)
            ax.set_xlabel("Learning rate")
            ax.set_title(f"{m} - {descricao}")
            for (r, c), v in np.ndenumerate(dados):
                texto = "–" if np.isnan(v) else fmt.format(v)
                rgba = im.cmap(im.norm(v)) if not np.isnan(v) else (1, 1, 1, 1)
                brilho = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(c, r, texto, ha="center", va="center",
                        color="black" if brilho > 0.5 else "white", fontsize=10)
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_efeitos(arquivo):
    """Efeito do batch size e das unidades densas (melhor valor sobre as demais variáveis)."""
    fatores = [("batch", "Batch size", BATCH_SIZES),
               ("unidades", "Unidades densas", UNIDADES_DENSAS)]
    fig, axes = plt.subplots(len(fatores), len(MODELOS),
                             figsize=(6 * len(MODELOS), 4.5 * len(fatores)), squeeze=False)
    for i, (coluna, rotulo, valores) in enumerate(fatores):
        for j, m in enumerate(MODELOS):
            ax = axes[i][j]
            for o in OTIMIZADORES:
                serie = (df[(df["modelo"] == m) & (df["otimizador"] == o)]
                         .groupby(coluna)["val_acc_final"].max().reindex(valores))
                ax.plot(range(len(valores)), serie.values, marker="o", label=o, color=CORES[o])
            ax.set_xticks(range(len(valores)))
            ax.set_xticklabels(valores)
            ax.set_xlabel(rotulo)
            ax.set_ylabel("Acurácia de validação final")
            ax.set_title(f"{m}: efeito de {rotulo.lower()}")
            ax.grid(True)
            if i == 0 and j == 0:
                ax.legend()
    fig.suptitle("Melhor acurácia de validação sobre as demais variáveis")
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_tempo(arquivo):
    """Custo x benefício: tempo total de treino x acurácia de validação."""
    fig, axes = plt.subplots(1, len(MODELOS), figsize=(6.5 * len(MODELOS), 5), squeeze=False)
    for ax, m in zip(axes[0], MODELOS):
        for o in OTIMIZADORES:
            sub = df[(df["modelo"] == m) & (df["otimizador"] == o)]
            ax.scatter(sub["tempo_total_s"], sub["val_acc_final"], label=o,
                       color=CORES[o], alpha=0.7)
        ax.set_ylim(0.90, 1.0)
        ax.set_xlabel("Tempo total de treinamento (s)")
        ax.set_ylabel("Acurácia de validação final")
        ax.set_title(f"{m} (pontos abaixo de 0,90 não exibidos)")
        ax.grid(True)
        ax.legend()
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


grafico_curvas("val_loss", "Loss de validação", f"{PREFIXO}curvas_val_loss.png", log=True)
grafico_curvas("val_accuracy", "Acurácia de validação", f"{PREFIXO}curvas_val_acc.png")
grafico_heatmaps("val_acc_final",
                 [("mean", "média sobre unidades e batch"),
                  ("max", "melhor combinação de unidades e batch")],
                 f"{PREFIXO}heatmap_acuracia.png", "{:.4f}", "viridis", vmin=0.90)
grafico_heatmaps("epoca_limiar", [("min", f"menor nº de épocas até val_acc >= {LIMIAR_CONVERGENCIA}")],
                 f"{PREFIXO}heatmap_convergencia.png", "{:.0f}", "viridis_r")
grafico_efeitos(f"{PREFIXO}efeito_batch_unidades.png")
grafico_tempo(f"{PREFIXO}tempo_vs_acuracia.png")


# ======================================================================
# AVALIAÇÃO FINAL NO TESTE (melhor configuração de cada modelo, escolhida pela validação)
# ======================================================================
print("\n=== Avaliação final no conjunto de teste ===")
linhas_finais, detalhes = [], {}

for m in MODELOS:
    melhor = (df[df["modelo"] == m]
              .sort_values(["val_acc_final", "tempo_total_s"], ascending=[False, True])
              .iloc[0])
    otim, lr = melhor["otimizador"], float(melhor["lr"])
    unid, batch = int(melhor["unidades"]), int(melhor["batch"])
    rotulo = f"{otim}, lr={lr}, unid={unid}, batch={batch}"
    print(f"\n{m}: retreinando a melhor configuração ({rotulo})")

    # Retreina (mesma semente): pode haver pequenas diferenças em relação à grade
    modelo, hist, tempos = treinar(m, otim, lr, unid, batch)

    inicio = time.time()
    y_pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
    tempo_pred = time.time() - inicio
    test_loss, _ = modelo.evaluate(X_test, y_test, verbose=0)

    linhas_finais.append({
        "modelo": m, "otimizador": otim, "lr": lr, "unidades": unid, "batch": batch,
        "parametros": modelo.count_params(),
        "acuracia": accuracy_score(y_test, y_pred),
        "precisao_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "loss_teste": test_loss,
        "tempo_treino_s": float(sum(tempos)),
        "tempo_predicao_s": tempo_pred,
    })
    detalhes[m] = {"y_pred": y_pred, "hist": hist, "rotulo": rotulo}
    modelo.save(f"{PREFIXO}melhor_{m.lower()}.keras")

comparacao = pd.DataFrame(linhas_finais)
comparacao.to_csv(f"{PREFIXO}comparacao_final.csv", index=False)
print("\n" + comparacao.round(4).to_string(index=False))


def grafico_melhores(arquivo):
    fig, axes = plt.subplots(len(MODELOS), 3, figsize=(18, 5 * len(MODELOS)), squeeze=False)
    for i, m in enumerate(MODELOS):
        d = detalhes[m]
        ConfusionMatrixDisplay(
            confusion_matrix(y_test, d["y_pred"]), display_labels=np.arange(10)
        ).plot(cmap="Blues", values_format="d", ax=axes[i][0], colorbar=False)
        axes[i][0].set_title(f"Matriz de confusão - {m}\n({d['rotulo']})", fontsize=10)

        for ax, (treino, val), rotulo in [
            (axes[i][1], ("loss", "val_loss"), "Loss"),
            (axes[i][2], ("accuracy", "val_accuracy"), "Acurácia"),
        ]:
            ax.plot(range(1, len(d["hist"][treino]) + 1), d["hist"][treino], label="Treinamento")
            ax.plot(range(1, len(d["hist"][val]) + 1), d["hist"][val], label="Validação")
            ax.set_title(f"{rotulo} por época - {m}")
            ax.set_xlabel("Época")
            ax.set_ylabel(rotulo)
            ax.legend()
            ax.grid(True)
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


grafico_melhores(f"{PREFIXO}melhores_modelos.png")

print(f"""
Arquivos gerados:
  {ARQ_CSV}, {ARQ_HIST}                 (resultados e curvas de todas as execuções)
  {PREFIXO}comparacao_final.csv                  (MLP x CNN no teste)
  {PREFIXO}curvas_val_loss.png, {PREFIXO}curvas_val_acc.png
  {PREFIXO}heatmap_acuracia.png, {PREFIXO}heatmap_convergencia.png
  {PREFIXO}efeito_batch_unidades.png, {PREFIXO}tempo_vs_acuracia.png
  {PREFIXO}melhores_modelos.png
""")
