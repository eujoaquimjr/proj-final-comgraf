"""
deteccao_cafe.py
================
Detecção e Classificação de Grãos de Café Defeituosos (PVA)
por Processamento de Imagem com OpenCV.

Disciplina: Computação Gráfica — UNIUBE 2026/1
Prof.: Igor Junqueira

Grãos Defeituosos — Categoria PVA:
  - Pretos  : grãos mortos/apodrecidos, coloração muito escura (V baixo no HSV).
  - Verdes  : grãos imaturos, coloração esverdeada (H ~35-85 no HSV).
  - Ardidos : grãos fermentados/oxidados, coloração marrom-acinzentada
              (H ~5-20, saturação moderada/alta no HSV).

Pipeline de Processamento:
  1. Pré-processamento  → suavização Gaussiana + conversão BGR→HSV.
  2. Segmentação        → thresholding HSV por faixa + operações morfológicas.
  3. Extração           → detecção de contornos + filtro de área mínima.
  4. Saída inteligente  → relatório no terminal (contagem + área média).
  5. Visualização       → máscara binária | imagem anotada (np.hstack).
"""

import sys
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Estruturas de Dados
# ---------------------------------------------------------------------------

@dataclass
class GraoDetectado:
    """Representa um grão defeituoso detectado na imagem.

    Attributes:
        id_grao    : índice sequencial do grão (base 1).
        categoria  : rótulo da categoria (Preto | Verde | Ardido).
        area_px    : área em pixels quadrados do contorno.
        bbox       : bounding box (x, y, largura, altura).
        contorno   : array de pontos do contorno (formato OpenCV).
    """
    id_grao:   int
    categoria: str
    area_px:   float
    bbox:      Tuple[int, int, int, int]
    contorno:  np.ndarray


@dataclass
class ResultadoAnalise:
    """Resultado consolidado da análise de uma imagem.

    Attributes:
        total_defeituosos : quantidade total de grãos PVA detectados.
        area_media_px     : área média dos grãos detectados (pixels²).
        graos             : lista de objetos GraoDetectado.
    """
    total_defeituosos: int = 0
    area_media_px:     float = 0.0
    graos:             List[GraoDetectado] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Faixas HSV para cada categoria de defeito
# ---------------------------------------------------------------------------
# Nota técnica: o espaço HSV do OpenCV usa H∈[0,179], S∈[0,255], V∈[0,255].
#
# • Pretos  → valor (V) muito baixo independentemente do matiz.
#             Lower: (  0,   0,   0)  Upper: (179,  255,  60)
#
# • Verdes  → matiz no intervalo verde (H~35 a ~85 no OpenCV = 70° a 170°).
#             Lower: ( 30,  40,  30)  Upper: ( 85, 255, 210)
#
# • Ardidos → matiz marrom/ferrugem (H~5 a ~20 ≈ 10° a 40°),
#             saturação moderada, valor intermediário.
#             Lower: (  5,  80,  30)  Upper: ( 22, 255, 150)

CATEGORIAS_HSV = {
    "Preto": (
        np.array([  0,   0,   0], dtype=np.uint8),
        np.array([179, 255,  60], dtype=np.uint8),
    ),
    "Verde": (
        np.array([ 30,  40,  30], dtype=np.uint8),
        np.array([ 85, 255, 210], dtype=np.uint8),
    ),
    "Ardido": (
        np.array([  5,  80,  30], dtype=np.uint8),
        np.array([ 22, 255, 150], dtype=np.uint8),
    ),
}

# Cores de anotação por categoria (BGR)
CORES_CATEGORIA = {
    "Preto":  (0,   0,   255),   # vermelho  — destaca ausência de cor
    "Verde":  (0,   200,  50),   # verde vivo
    "Ardido": (0,   140, 255),   # laranja
}

# Área mínima para aceitar um blob como grão (elimina ruídos minúsculos)
AREA_MINIMA_PX: int = 300

# Kernel morfológico quadrado 5×5
KERNEL_MORFO: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


# ---------------------------------------------------------------------------
# 1. Pré-processamento
# ---------------------------------------------------------------------------

def carregar_imagem(caminho: str) -> np.ndarray:
    """Carrega uma imagem do disco e valida sua existência.

    Args:
        caminho: Caminho absoluto ou relativo para o arquivo de imagem.

    Returns:
        Imagem carregada no formato BGR (uint8, 3 canais).

    Raises:
        FileNotFoundError: Se o arquivo não existir ou não puder ser lido.
    """
    imagem = cv2.imread(caminho)
    if imagem is None:
        raise FileNotFoundError(
            f"Não foi possível carregar a imagem: '{caminho}'.\n"
            "Verifique se o caminho está correto e se o arquivo é uma imagem válida."
        )
    return imagem


def preprocessar(imagem_bgr: np.ndarray, tamanho_kernel: Tuple[int, int] = (5, 5)) -> np.ndarray:
    """Aplica suavização Gaussiana e converte o espaço de cor para HSV.

    A suavização Gaussiana reduz ruído de alta frequência espacial (granularidade
    do sensor, compressão JPEG) antes da segmentação por limiar de cor, evitando
    falsos positivos oriundos de pixels isolados ruidosos.

    A conversão para HSV desacopla a luminância (V) do matiz (H) e da saturação
    (S), tornando o limiar de cor mais robusto a variações de iluminação.

    Args:
        imagem_bgr    : Imagem de entrada em BGR.
        tamanho_kernel: Dimensões do kernel Gaussiano (deve ser ímpar × ímpar).

    Returns:
        Imagem suavizada convertida para o espaço HSV.
    """
    suavizada = cv2.GaussianBlur(imagem_bgr, tamanho_kernel, sigmaX=0)
    hsv = cv2.cvtColor(suavizada, cv2.COLOR_BGR2HSV)
    return hsv


# ---------------------------------------------------------------------------
# 2. Segmentação e Morfologia
# ---------------------------------------------------------------------------

def gerar_mascara_categoria(
    imagem_hsv: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Gera a máscara binária para uma faixa HSV específica.

    Aplica cv2.inRange para isolar pixels dentro da faixa [lower, upper],
    seguido de operações morfológicas para remover ruídos e fechar buracos:
      • MORPH_OPEN  (erosão → dilatação): elimina blobs pequenos (falsos positivos).
      • MORPH_CLOSE (dilatação → erosão): preenche lacunas internas dos grãos.

    Args:
        imagem_hsv: Imagem de entrada no espaço HSV.
        lower     : Limite inferior do intervalo HSV (array shape (3,)).
        upper     : Limite superior do intervalo HSV (array shape (3,)).

    Returns:
        Máscara binária refinada (uint8): 255 = defeito, 0 = fundo.
    """
    mascara_bruta = cv2.inRange(imagem_hsv, lower, upper)

    # Abertura morfológica: elimina ruídos menores que o kernel
    sem_ruido = cv2.morphologyEx(mascara_bruta, cv2.MORPH_OPEN,  KERNEL_MORFO)

    # Fechamento morfológico: preenche furos internos nos grãos
    refinada = cv2.morphologyEx(sem_ruido,    cv2.MORPH_CLOSE, KERNEL_MORFO)

    return refinada


def combinar_mascaras(mascaras: List[np.ndarray]) -> np.ndarray:
    """Combina múltiplas máscaras binárias por operação OR bit-a-bit.

    Args:
        mascaras: Lista de máscaras binárias de mesma dimensão.

    Returns:
        Máscara combinada onde qualquer categoria ativa um pixel.
    """
    combinada = np.zeros_like(mascaras[0])
    for m in mascaras:
        combinada = cv2.bitwise_or(combinada, m)
    return combinada


# ---------------------------------------------------------------------------
# 3. Detecção de Contornos e Regras de Negócio
# ---------------------------------------------------------------------------

def detectar_graos(
    mascara: np.ndarray,
    categoria: str,
    id_inicial: int = 1,
) -> List[GraoDetectado]:
    """Extrai contornos da máscara e aplica filtro de área mínima.

    Utiliza RETR_EXTERNAL para recuperar somente contornos externos
    (descarta hierarquias internas) e CHAIN_APPROX_SIMPLE para comprimir
    segmentos horizontais/verticais/diagonais, reduzindo memória.

    Args:
        mascara   : Máscara binária refinada para uma categoria.
        categoria : Rótulo textual da categoria (ex: "Preto").
        id_inicial: ID a ser atribuído ao primeiro grão encontrado.

    Returns:
        Lista de GraoDetectado que passaram no filtro de área mínima.
    """
    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    graos: List[GraoDetectado] = []
    id_atual = id_inicial

    for cnt in contornos:
        area = cv2.contourArea(cnt)
        if area < AREA_MINIMA_PX:
            continue  # descarta blobs minúsculos (poeira, reflexos)

        bbox = cv2.boundingRect(cnt)
        graos.append(
            GraoDetectado(
                id_grao=id_atual,
                categoria=categoria,
                area_px=area,
                bbox=bbox,
                contorno=cnt,
            )
        )
        id_atual += 1

    return graos


# ---------------------------------------------------------------------------
# 4. Saída Inteligente
# ---------------------------------------------------------------------------

def calcular_resultado(graos: List[GraoDetectado]) -> ResultadoAnalise:
    """Consolida a lista de grãos em um objeto ResultadoAnalise.

    Args:
        graos: Lista completa de grãos defeituosos detectados.

    Returns:
        ResultadoAnalise preenchido com contagens e médias.
    """
    total = len(graos)
    area_media = float(np.mean([g.area_px for g in graos])) if total > 0 else 0.0
    return ResultadoAnalise(
        total_defeituosos=total,
        area_media_px=round(area_media, 2),
        graos=graos,
    )


def imprimir_relatorio(resultado: ResultadoAnalise) -> None:
    """Imprime no terminal um relatório sumarizado da análise.

    Args:
        resultado: Objeto ResultadoAnalise com os dados consolidados.
    """
    sep = "=" * 55
    print(f"\n{sep}")
    print("  RELATÓRIO — INSPEÇÃO DE GRÃOS DE CAFÉ (PVA)")
    print(sep)
    print(f"  Total de grãos defeituosos detectados : {resultado.total_defeituosos}")
    print(f"  Área média dos grãos defeituosos      : {resultado.area_media_px:.1f} px²")

    if resultado.graos:
        print(f"\n  {'ID':>4}  {'Categoria':<10}  {'Área (px²)':>12}  {'BBox (x,y,w,h)'}")
        print("  " + "-" * 51)
        for g in resultado.graos:
            x, y, w, h = g.bbox
            print(f"  {g.id_grao:>4}  {g.categoria:<10}  {g.area_px:>12.1f}  ({x},{y},{w},{h})")

    por_categoria: dict = {}
    for g in resultado.graos:
        por_categoria[g.categoria] = por_categoria.get(g.categoria, 0) + 1
    if por_categoria:
        print(f"\n  Distribuição por categoria:")
        for cat, qtd in sorted(por_categoria.items()):
            print(f"    • {cat:<10}: {qtd}")

    print(sep + "\n")


# ---------------------------------------------------------------------------
# 5. Interface Visual
# ---------------------------------------------------------------------------

def anotar_imagem(
    imagem_bgr: np.ndarray,
    graos: List[GraoDetectado],
) -> np.ndarray:
    """Sobrepõe bounding boxes, contornos e rótulos na imagem original.

    Para cada grão defeituoso detectado, desenha:
      • Contorno preenchido semi-transparente na cor da categoria.
      • Bounding box sólido na cor da categoria.
      • Texto "<ID>-<Categoria>" acima do bounding box.

    Args:
        imagem_bgr: Imagem original em BGR (não modificada in-place).
        graos      : Lista de GraoDetectado para anotação.

    Returns:
        Cópia da imagem com todas as anotações sobrepostas.
    """
    anotada = imagem_bgr.copy()
    overlay = imagem_bgr.copy()

    for g in graos:
        cor = CORES_CATEGORIA.get(g.categoria, (0, 0, 255))
        x, y, w, h = g.bbox

        # Preenchimento semi-transparente do contorno (alpha blending)
        cv2.drawContours(overlay, [g.contorno], -1, cor, thickness=cv2.FILLED)

        # Bounding box sólido
        cv2.rectangle(anotada, (x, y), (x + w, y + h), cor, thickness=2)

        # Contorno do grão
        cv2.drawContours(anotada, [g.contorno], -1, cor, thickness=2)

        # Rótulo com ID e categoria
        rotulo = f"#{g.id_grao} {g.categoria}"
        pos_texto = (x, max(y - 6, 14))
        cv2.putText(
            anotada, rotulo, pos_texto,
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            anotada, rotulo, pos_texto,
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, cor, 1, cv2.LINE_AA,
        )

    # Aplica transparência (30 %) do overlay de preenchimento
    cv2.addWeighted(overlay, 0.30, anotada, 0.70, 0, anotada)
    return anotada


def montar_exibicao(
    mascara_combinada: np.ndarray,
    imagem_anotada: np.ndarray,
) -> np.ndarray:
    """Concatena horizontalmente a máscara binária e a imagem anotada.

    Converte a máscara (1 canal) para BGR para permitir a concatenação
    com a imagem colorida anotada (3 canais).

    Args:
        mascara_combinada: Máscara binária resultante (uint8, 1 canal).
        imagem_anotada   : Imagem BGR com anotações sobrepostas.

    Returns:
        Imagem concatenada horizontalmente: [MÁSCARA | ANOTADA].
    """
    mascara_bgr = cv2.cvtColor(mascara_combinada, cv2.COLOR_GRAY2BGR)

    # Adiciona legendas
    cv2.putText(mascara_bgr, "MASCARA (antes)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(imagem_anotada, "DETECCAO (depois)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    return np.hstack([mascara_bgr, imagem_anotada])


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def executar_pipeline(caminho_imagem: str) -> ResultadoAnalise:
    """Executa a pipeline completa de detecção de grãos defeituosos.

    Orquestra todas as etapas: pré-processamento → segmentação →
    extração → relatório → visualização.

    Args:
        caminho_imagem: Caminho para a imagem de entrada.

    Returns:
        ResultadoAnalise com os dados consolidados da inspeção.
    """
    # ── 1. Pré-processamento ────────────────────────────────────────────────
    imagem_bgr = carregar_imagem(caminho_imagem)
    imagem_hsv = preprocessar(imagem_bgr, tamanho_kernel=(5, 5))

    # ── 2. Segmentação por categoria ────────────────────────────────────────
    mascaras_por_categoria: dict[str, np.ndarray] = {}
    for categoria, (lower, upper) in CATEGORIAS_HSV.items():
        mascaras_por_categoria[categoria] = gerar_mascara_categoria(
            imagem_hsv, lower, upper
        )

    mascara_total = combinar_mascaras(list(mascaras_por_categoria.values()))

    # ── 3. Detecção de contornos com filtro de área ─────────────────────────
    todos_graos: List[GraoDetectado] = []
    proximo_id = 1
    for categoria, mascara in mascaras_por_categoria.items():
        graos_cat = detectar_graos(mascara, categoria, id_inicial=proximo_id)
        todos_graos.extend(graos_cat)
        proximo_id += len(graos_cat)

    # ── 4. Saída inteligente ────────────────────────────────────────────────
    resultado = calcular_resultado(todos_graos)
    imprimir_relatorio(resultado)

    # ── 5. Interface visual ─────────────────────────────────────────────────
    imagem_anotada = anotar_imagem(imagem_bgr, todos_graos)
    tela = montar_exibicao(mascara_total, imagem_anotada)

    # Redimensiona se a imagem for muito larga para caber na tela
    altura_max = 720
    if tela.shape[0] > altura_max:
        escala = altura_max / tela.shape[0]
        nova_largura = int(tela.shape[1] * escala)
        tela = cv2.resize(tela, (nova_largura, altura_max), interpolation=cv2.INTER_AREA)

    cv2.imshow("Inspeção de Grãos de Café — PVA Detector", tela)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return resultado


# ---------------------------------------------------------------------------
# Gerador de imagem de teste (demo sem imagem real)
# ---------------------------------------------------------------------------

def gerar_imagem_demo(caminho_saida: str = "imagem_teste.jpg") -> str:
    """Gera uma imagem sintética com grãos de café simulados para demonstração.

    Cria um fundo bege-escuro e posiciona elipses com as cores características
    das três categorias PVA, permitindo testar a pipeline sem uma imagem real.

    Args:
        caminho_saida: Caminho onde a imagem de demo será salva.

    Returns:
        O caminho da imagem gerada.
    """
    altura, largura = 480, 640
    imagem = np.full((altura, largura, 3), (80, 100, 120), dtype=np.uint8)

    rng = np.random.default_rng(seed=42)

    grãos_demo = [
        # (cx, cy, eixo_maior, eixo_menor, angulo, cor_BGR)
        # Grãos pretos (defeito: Preto)
        (80,  80,  40, 28, 15,  (15,  15,  15)),
        (200, 150, 35, 25,  0,  (20,  18,  20)),
        (500, 380, 38, 27, 30,  (10,  10,  12)),
        # Grãos verdes (defeito: Verde)
        (300, 100, 42, 30, 10,  (30, 130,  40)),
        (420, 250, 38, 26, 45,  (25, 115,  35)),
        (140, 350, 40, 28, 20,  (28, 120,  38)),
        # Grãos ardidos (defeito: Ardido — marrom escuro)
        (540, 100, 40, 29,  5,  (30,  70, 120)),
        (370, 380, 37, 26, 55,  (28,  65, 110)),
        (260, 290, 41, 30, 35,  (32,  72, 125)),
        # Grãos saudáveis (não devem ser detectados)
        (460, 170, 38, 27, 25,  (60, 140, 180)),
        (160, 220, 36, 25, 40,  (55, 135, 175)),
    ]

    for (cx, cy, a, b, ang, cor) in grãos_demo:
        # Adiciona leve variação de cor para simular textura
        variacao = rng.integers(-8, 9, size=3)
        cor_var = tuple(
            int(np.clip(c + v, 0, 255))
            for c, v in zip(cor, variacao)
        )
        cv2.ellipse(imagem, (cx, cy), (a, b), ang, 0, 360, cor_var, -1)
        # Borda levemente mais escura
        cv2.ellipse(imagem, (cx, cy), (a, b), ang, 0, 360,
                    tuple(max(c - 20, 0) for c in cor_var), 2)

    # Adiciona ruído Gaussiano leve para simular condições reais
    ruido = rng.normal(0, 6, imagem.shape).astype(np.int16)
    imagem = np.clip(imagem.astype(np.int16) + ruido, 0, 255).astype(np.uint8)

    cv2.imwrite(caminho_saida, imagem)
    print(f"[INFO] Imagem de demonstração gerada: '{caminho_saida}'")
    return caminho_saida


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Se nenhum argumento for passado, gera e usa a imagem de demonstração
    if len(sys.argv) < 2:
        print("[AVISO] Nenhum caminho de imagem fornecido.")
        print("[INFO]  Gerando imagem de demonstração sintética...\n")
        caminho = gerar_imagem_demo("imagem_teste.jpg")
    else:
        caminho = sys.argv[1]

    try:
        executar_pipeline(caminho)
    except FileNotFoundError as erro:
        print(f"[ERRO] {erro}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Execução interrompida pelo usuário.")
        cv2.destroyAllWindows()
        sys.exit(0)
    except Exception as erro:
        print(f"[ERRO INESPERADO] {type(erro).__name__}: {erro}", file=sys.stderr)
        cv2.destroyAllWindows()
        sys.exit(1)
