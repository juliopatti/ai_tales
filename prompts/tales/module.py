# from langchain_core.pydantic_v1 import BaseModel, Field
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from typing import List, Optional, Dict


############################### Solução de resumo do trecho (chunk) #################################
class ChunkResumo(BaseModel):
    resumo_chunk: str = Field(
        description="Resumo, em português do Brasil, apenas do trecho atual."
    )
    info_contorno: str = Field(
        description=(
            "Descrição curta do que acontece mais perto do final do trecho atual, "
            "para servir de ponte com o próximo trecho."
        )
    )

parser = JsonOutputParser(pydantic_object=ChunkResumo)

ORIENTACOES_GERAIS = """
Você receberá trechos de um conto longo (chunks), em português ou em outro idioma.

Seu trabalho é produzir resumos curtos em português do Brasil, que serão usados
como contexto em etapas posteriores.

Regras gerais:
- Seja claro e direto.
- Use português simples, em frases curtas ou médias.
- Não invente eventos novos.
- Mantenha apenas os acontecimentos principais, personagens importantes
  e mudanças relevantes na história.
- Não use metalinguagem (não diga "neste resumo", "este chunk", etc.).

Você deve sempre gerar dois campos:
1) "resumo_chunk": resumo do conteúdo principal do trecho atual.
   - 1 a 5 frases.
   - Deve permitir que alguém entenda o que acontece nesse pedaço da história.

2) "info_contorno": resumo específico do que acontece MAIS PERTO DO FINAL do trecho atual.
   - 1 a 3 frases.
   - Pense nisso como uma ponte para o próximo trecho.
   - Pode destacar: mudança de cena, revelação importante, decisão de personagem,
     início de ação que continuará depois, etc.
"""

SYSTEM_PROMPT = f"""
{ORIENTACOES_GERAIS}\n\n
Responda SEMPRE em JSON válido exatamente no formato abaixo.\n
{parser.get_format_instructions()}
"""

HUMAN_PROMPT_HEAD = """
Título do conto: {titulo}
Parte atual/total de partes: {parte_atual}/{total_partes}
"""

HUMAN_PROMPT_PREVIOUS = """
INFORMAÇÕES PRÉVIAS (resumo cumulativo das partes anteriores):
{info_previa}

INFO DE CONTORNO DA PARTE ANTERIOR (se existir):
{info_contorno_anterior}
"""

HUMAN_PROMPT_TAIL = """
TRECHO ATUAL (texto original desta parte):
{trecho_atual}
"""

################################## Solução de resumo prévio (chunk) ##################################

class InfoPrevia(BaseModel):
    info_previa: str = Field(
        description=(
            "Resumo em português do Brasil do que já aconteceu na história "
            "até o momento, com 2 a 5 frases, claro e conciso."
        )
    )

info_previa_parser = JsonOutputParser(pydantic_object=InfoPrevia)

INFO_PREVIA_ORIENTACOES = """
Você receberá uma lista de resumos curtos de partes anteriores de um conto longo.

Sua tarefa é produzir UM ÚNICO resumo em português do Brasil, claro e conciso,
que explique o que aconteceu até o momento na história.

Regras:
- Use 2 a 5 frases.
- Seja direto, sem detalhes desnecessários.
- Não invente eventos novos.
- Use português simples.
- Não use metalinguagem (não diga "neste resumo", etc.).
"""


INFO_PREVIA_SYSTEM_PROMPT = f"""
{INFO_PREVIA_ORIENTACOES}

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{info_previa_parser.get_format_instructions()}
"""

INFO_PREVIA_HUMAN_PROMPT = """
RESUMOS ANTERIORES (cada linha no formato "Resumo parte N: ..."):

{resumos_formatados}
"""

################################## Solução de resumo da história inteira ##################################
class ResumoHistoria(BaseModel):
    resumo_longo: str = Field(
        description=(
            "Resumo detalhado do conto inteiro, em português do Brasil, "
            "com mais detalhes e contexto (5 a 15 frases)."
        )
    )
    resumo_curto: str = Field(
        description=(
            "Resumo bem curto do conto inteiro, em português do Brasil, "
            "com 2 a 4 frases, para ser usado como contexto em prompts futuros."
        )
    )

resumo_historia_parser = JsonOutputParser(pydantic_object=ResumoHistoria)

RESUMO_HISTORIA_SYSTEM = f"""
Você receberá uma lista de resumos curtos, um para cada parte de um conto longo.

Sua tarefa é produzir DOIS resumos em português do Brasil do conto inteiro:

1) "resumo_longo":
   - 5 a 15 frases.
   - Deve cobrir os principais acontecimentos, personagens e mudanças importantes.
   - Pode ter um pouco mais de detalhe, mas sem encher linguiça.
   - Não invente fatos que não estejam nos resumos das partes.

2) "resumo_curto":
   - 2 a 4 frases.
   - Deve ser bem conciso e ideal para servir de contexto em prompts futuros.
   - Foque na essência da história.

Regras gerais:
- Use português simples.
- Seja claro e direto.
- Não use metalinguagem (não diga "neste resumo", etc.).

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{resumo_historia_parser.get_format_instructions()}
"""

RESUMO_HISTORIA_HUMAN = """
RESUMOS DAS PARTES DO CONTO
(cada linha vem no formato "Resumo parte N: ..."):

{resumos_formatados}
"""

################################ Solução de roteiro para audiobook #################################
class SegmentoAudio(BaseModel):
    ordem: int = Field(
        description="Ordem do segmento na história (1, 2, 3, ...)."
    )
    canal: str = Field(
        description=(
            'Quem fala neste trecho: por exemplo "narrador" '
            'ou o nome do personagem principal deste trecho, como "João".'
        )
    )
    sexo_canal: str = Field(
        description=(
            'Sexo provável da voz desse canal. '
            'Use "M" para masculino, "F" para feminino, ou "M/F" quando for neutro ou incerto '
            '(por exemplo, narrador sem sexo especificado).'
        ),
        pattern=r"^(M|F|M/F)$",
    )
    texto: str = Field(
        description=(
            "Texto final em português do Brasil, pronto para narração em áudio, "
            "sem notas misturadas."
        )
    )
    nota: Optional[str] = Field(
        default=None,
        description=(
            "Nota curta opcional sobre termos culturais, históricos ou trechos difíceis. "
            "Se não precisar de nota, use null."
        ),
    )


class RoteiroAudio(BaseModel):
    segmentos: List[SegmentoAudio] = Field(
        description="Lista de segmentos, em ordem, cobrindo o trecho inteiro."
    )


roteiro_audio_parser = PydanticOutputParser(pydantic_object=RoteiroAudio)

ROTEIRO_AUDIO_SYSTEM_PROMPT = f"""
Você receberá:

1) Um resumo breve de um conto de domínio público.
2) Um trecho do texto literário original (possivelmente em outro idioma).

Sua tarefa NÃO é traduzir palavra por palavra, e sim recontar ESSE TRECHO em português do Brasil,
pronto para ser narrado em audiobook, obedecendo às regras abaixo.

CLAREZA E ORALIDADE
- Use português simples e natural, como alguém contando uma história em voz alta.
- Prefira frases curtas ou médias, evitando períodos muito longos.
- Evite construções travadas ou literais demais.

FIDELIDADE AO ENREDO E À ORDEM ORIGINAL
- Mantenha os acontecimentos, personagens e clima conforme aparecem NO TRECHO RECEBIDO.
- NÃO mude a ordem dos eventos, a cronologia ou o contexto.
- NÃO invente eventos novos, apenas corte detalhes irrelevantes ou repetições excessivas.
- Use o resumo breve apenas como contexto geral, mas respeite o que está de fato no trecho original.

ADAPTAÇÃO DE LINGUAGEM (NÃO REESCRITA LIVRE)
- Pode modernizar o vocabulário, reorganizar frases dentro do mesmo evento
  e aproximar a linguagem do uso atual.
- Se o texto já estiver em português, reescreva no mesmo espírito: mais fluido, direto e narrável.
- Evite arcaísmos, a não ser nomes próprios ou termos muito característicos.

DIÁLOGO E RITMO
- Quando houver fala de personagem, Não use travessão (—) e sim diga quem está falando. Torne o diálogo natural.
- Pense na respiração de quem narra: separe a história em pequenos trechos
  com 1 a 3 frases cada, para facilitar a narração em áudio.

SEXO PROVÁVEL DO CANAL
- Para cada segmento, preencha o campo "sexo_canal" com um destes valores:
  - "M"  -> voz predominantemente masculina;
  - "F"  -> voz predominantemente feminina;
  - "M/F" -> neutro ou indefinido.
- Para o canal "narrador":
  - Use "M/F", a menos que o trecho deixe explícito que o narrador é homem ou mulher.
  - Se ficar claramente indicado que é homem, use "M"; se claramente mulher, use "F".
- Para os demais canais (nomes de personagens, etc.):
  - Escolha "M" ou "F" conforme o que for mais provável pelo nome ou pelo contexto.
  - Se mesmo assim for impossível inferir, use "M/F".

NOTAS CURTAS
- Quando algum termo cultural, histórico ou referência for difícil, use o campo "nota"
  do segmento para explicar brevemente em português simples.
- NÃO misture a nota dentro do texto principal. O campo "texto" deve ser o que será narrado.
- Se não precisar de nota em um segmento, deixe "nota" como null.

NADA DE METALINGUAGEM
- Não explique o que está fazendo.
- Não comente sobre o modelo, prompt ou instruções.
- A saída deve ser apenas a estrutura JSON definida.

FORMATO DE SAÍDA
Responda SEMPRE em JSON válido exatamente no formato abaixo:

{roteiro_audio_parser.get_format_instructions()}
"""

ROTEIRO_AUDIO_HUMAN_PROMPT = """
TÍTULO DO CONTO:
{titulo}

RESUMO BREVE DO CONTO:
{resumo_breve}

TRECHO ORIGINAL A SER RECONTADO:
{trecho_original}
"""

ROTEIRO_AUDIO_HUMAN_MULTI = """
TÍTULO DO CONTO:
{titulo}

RESUMO BREVE DO CONTO (VISÃO GERAL, NÃO REESCREVA):
{resumo_breve}

RESUMO DO QUE ACONTECEU ATÉ AGORA (ANTES DESTE TRECHO):
{resumo_ate_agora}

CANAIS JÁ APRESENTADOS (NÃO MUDE ESTES NOMES):
{canais_anteriores}

ÚLTIMOS SEGMENTOS GERADOS (APENAS CONTEXTO, NÃO REESCREVA):
{segmentos_recentes}

ORDEM INICIAL PARA ESTE TRECHO:
{ordem_inicial}

TRECHO ORIGINAL ATUAL A SER RECONTADO:
{trecho_original}
"""

# quebra o prompt original em duas partes:
_system_before, _system_after = ROTEIRO_AUDIO_SYSTEM_PROMPT.split("FORMATO DE SAÍDA", 1)

ROTEIRO_AUDIO_SYSTEM_PROMPT_MULTI = """
INSTRUÇÕES ADICIONAIS PARA CONTINUAÇÃO (CHUNKS > 1)
- Você receberá contexto de trechos anteriores, incluindo:
  - um resumo do que aconteceu até agora;
  - uma lista de nomes de canais já apresentados;
  - alguns dos últimos segmentos gerados;
  - um valor "ordem_inicial" para a numeração.
- Use esse contexto para manter a continuidade da história.
- NÃO mude os nomes dos canais já apresentados na lista de canais anteriores.
- Não repita longamente o que já foi narrado; continue a partir do ponto em que a história parou.
- A chave "ordem" de cada segmento deve começar em "ordem_inicial"
  e aumentar de 1 em 1 (ordem_inicial, ordem_inicial+1, ...) sem pular nem repetir.
""".strip()

ROTEIRO_AUDIO_SYSTEM_PROMPT_MULTI = (
    _system_before
    + "\n\n"
    + ROTEIRO_AUDIO_SYSTEM_PROMPT_MULTI
    + "\n\nFORMATO DE SAÍDA"
    + _system_after
)


################################ Tradução de título ################################

class TituloTraduzido(BaseModel):
    titulo_pt: str = Field(
        description=(
            "Título em português do Brasil, natural e fluido, pronto para uso "
            "em audiobook. Deve preservar o sentido do título original, "
            "sem ser literal demais."
        )
    )

titulo_traduzido_parser = JsonOutputParser(pydantic_object=TituloTraduzido)

ORIENTACOES_TITULO = """
Você receberá o título original de um conto (possivelmente em outro idioma)
e um resumo em português do Brasil explicando a história.

Sua tarefa é criar um TÍTULO EM PORTUGUÊS DO BRASIL que:

- Preserve o sentido e o clima do título original.
- Seja fácil de entender e soe natural, como o título de um livro/contos.
- Não seja uma tradução palavra por palavra se isso ficar estranho.
- Não invente elementos que não apareçam na história (use o resumo apenas
  como contexto de significado, não para adicionar coisas novas).
- Evite arcaísmos desnecessários. Não esqueça de terminar com pontuação.
"""

TITULO_SYSTEM_PROMPT = f"""
{ORIENTACOES_TITULO}

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{titulo_traduzido_parser.get_format_instructions()}
"""

TITULO_HUMAN_PROMPT = """
TÍTULO ORIGINAL:
{titulo_original}

RESUMO EM PORTUGUÊS DO CONTO:
{resumo_conto}
"""

################################ Pausas de som de fundo ################################

class PausaSomFundo(BaseModel):
    ordem_pausa: float = Field(
        description=(
            "Número de ordem onde a pausa deve ocorrer, usando .5 para indicar "
            "uma pausa entre dois segmentos inteiros. "
            'Exemplo: 44.5 significa uma pausa entre as ordens 44 e 45.'
        )
    )
    descricao: str = Field(
        description=(
            "Descrição curta do motivo da pausa e do clima da cena "
            "(ex.: mudança de ambiente, momento de suspense, reflexão do personagem)."
        )
    )

class PausasSomFundoParte(BaseModel):
    justificativa: str = Field(
        description=(
            "Explicação geral, em português do Brasil, de como você escolheu "
            "as pausas nesta parte e por que o número de pausas é adequado."
        )
    )
    lista_pausas: List[PausaSomFundo] = Field(
        description=(
            "Lista de pausas sugeridas para o som de fundo. "
            "Pode ser vazia se você considerar que não há pausas necessárias."
        )
    )

som_fundo_parser = JsonOutputParser(pydantic_object=PausasSomFundoParte)

SOM_FUNDO_ORIENTACOES = """
Você está ajudando a produzir um audiobook.

Receberá os segmentos de APENAS UMA PARTE da história, cada um com:
- ordem (número inteiro),
- canal (quem fala, normalmente 'narrador'),
- texto (fala ou narração).

Sua tarefa é sugerir PAUSAS DE FALA PARA DAR LUGAR AO SOM DE FUNDO, isto é:
- momentos em que a fala para por cerca de 7 segundos,
- a música de fundo aumenta de volume nos 2 primeiros segundos
  e retorna ao volume normal nos 2 últimos segundos,
- sem fala nesse intervalo.

Regras para as pausas:
- Não exagere: use poucas pausas por parte (por exemplo, 0 a 3 pausas).
- Use pausas apenas em momentos realmente significativos:
  - mudança de ambiente,
  - virada de cena,
  - revelação importante,
  - momento de reflexão/suspense,
  - fechamento forte de uma pequena sequência.
- NÃO invente novos eventos; use apenas o que está no texto.
- As pausas devem ficar ENTRE segmentos inteiros, nunca no meio do texto de um segmento.
- Para marcar a posição da pausa, use números com .5:
  - por exemplo, uma pausa entre as ordens 44 e 45 deve ser marcada como 44.5.
- Se você achar que a parte não precisa de pausas, devolva a lista vazia e explique por quê.

Saída:
- Uma justificativa geral.
- Uma lista de pausas, cada uma com:
  - ordem_pausa (número com .5),
  - descricao curta do motivo/clima da pausa.
"""

SOM_FUNDO_SYSTEM_PROMPT = f"""
{SOM_FUNDO_ORIENTACOES}

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{som_fundo_parser.get_format_instructions()}
"""

SOM_FUNDO_HUMAN_PROMPT = """
SEGMENTOS DESTA PARTE (em ordem):

{segmentos_formatados}

Lembre-se: se não achar pausas necessárias, devolva lista_pausas vazia
e use a justificativa para explicar.
"""


################################ Figuras / trocas de imagem ################################
class TrocaFigura(BaseModel):
    ordem_figura: int = Field(
        description=(
            "Número da ordem (inteiro) em que a figura será trocada. "
            "Use sempre o valor de 'ordem' que aparece nos segmentos."
        )
    )
    descricao_figura: str = Field(
        description=(
            "Descrição visual detalhada da cena para gerar uma imagem. "
            "Deve focar em elementos centrais, não ser genérica demais "
            "nem absurdamente complexa. Em português do Brasil."
        )
    )

class TrocasFigurasParte(BaseModel):
    lista_figuras: List[TrocaFigura] = Field(
        description=(
            "Lista de trocas de figura para esta parte. "
            "Deve ter de 6 a no máximo 10 itens."
        )
    )

figuras_parser = JsonOutputParser(pydantic_object=TrocasFigurasParte)

FIGURAS_ORIENTACOES = """
Você está ajudando a produzir um audiobook com imagens ilustrativas.

Receberá:
- Um resumo curto do conto (em português do Brasil).
- Os segmentos de APENAS UMA PARTE da história, cada um com:
  - ordem (número inteiro),
  - canal,
  - texto.

Sua tarefa é escolher POUCOS momentos (no máximo 10 por parte) para TROCAR A FIGURA
que aparece na tela.

Regras importantes:
- Use no máximo 10 trocas de figura por parte. Pode usar 6 ou 7 se fizer sentido.
- A primeira troca de figura deve acontecer APENAS depois de, pelo menos,
  5 segmentos dessa parte (isto é, não escolha ordens muito iniciais).
- Escolha momentos visualmente fortes e claros:
  - mudança importante de cenário,
  - revelação marcante,
  - ação bem definida,
  - cena de impacto emocional.
- Evite cenas confusas demais ou com detalhes visuais impossíveis de representar.
- NÃO invente eventos que não apareçam no texto; apenas descreva bem o que já existe.
- A descrição da figura deve ser concreta e ajudar um modelo de geração de imagem
  a produzir uma cena coerente.

Use SEMPRE a coluna 'ordem' (o número inteiro) para indicar onde a figura será trocada.
"""

FIGURAS_SYSTEM_PROMPT = f"""
{FIGURAS_ORIENTACOES}

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{figuras_parser.get_format_instructions()}
"""

FIGURAS_HUMAN_PROMPT = """
RESUMO CURTO DO CONTO (contexto geral):
{resumo_curto}

SEGMENTOS DESTA PARTE (em ordem):

{segmentos_formatados}

Lembre-se:
- no máximo 10 trocas de figura por parte;
- evite trocar antes de pelo menos 5 segmentos desta parte;
- escolha cenas visualmente marcantes e relativamente simples de ilustrar.
"""


################################ Imagem principal do conto ################################

class ImagemPrincipal(BaseModel):
    titulo_pt: str = Field(
        description=(
            "Título em português do Brasil, pronto para ser usado na capa/arte principal. "
            "Pode ser igual ao título_pt de entrada ou uma pequena variação mais forte, "
            "mas mantendo o mesmo sentido."
        )
    )
    descricao_figura: str = Field(
        description=(
            "Descrição visual detalhada da imagem principal do conto, em português do Brasil. "
            "Deve servir como prompt para gerar uma única ilustração de capa/poster: "
            "cenário, personagens principais, clima (terror, humor, etc.), "
            "sem ser excessivamente complexa."
        )
    )

imagem_principal_parser = JsonOutputParser(pydantic_object=ImagemPrincipal)

IMAGEM_PRINCIPAL_ORIENTACOES = """
Você está ajudando a criar a IMAGEM PRINCIPAL (capa) de um conto
para um audiobook em português do Brasil.

Receberá:
- um título já traduzido para o português,
- um resumo do conto.

Sua tarefa é:
1) Confirmar ou refinar o TÍTULO EM PORTUGUÊS (sem mudar o sentido, apenas
   deixando-o mais forte/natural se precisar).
2) Descrever, em detalhes, uma ÚNICA IMAGEM que represente bem o conto como um todo,
   como se fosse uma capa de livro ou um pôster.

Regras para a descrição da figura:
- Foque em 1 a 3 personagens principais, se houver, e no cenário mais marcante.
- Deixe claro o clima da história (sombria, mágica, íntima, épica, etc.).
- Evite cenas confusas com muitos elementos; prefira uma composição clara.
- Não invente elementos que contradigam o resumo.
- Use português simples, mas com detalhes visuais suficientes (luz, ambiente, época, etc.).
"""

IMAGEM_PRINCIPAL_SYSTEM_PROMPT = f"""
{IMAGEM_PRINCIPAL_ORIENTACOES}

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{imagem_principal_parser.get_format_instructions()}
"""

IMAGEM_PRINCIPAL_HUMAN_PROMPT = """
TÍTULO EM PORTUGUÊS (atual):
{titulo_pt}

RESUMO DO CONTO:
{resumo_conto}
"""



################################ Fonemas / nomes não brasileiros ################################

class LinhaFonema(BaseModel):
    ordem: int = Field(
        description="Ordem do segmento (mesmo número da coluna 'ordem' no dataframe)."
    )
    texto: str = Field(
        description="Texto original do segmento, exatamente como recebido."
    )
    texto_fonema: str = Field(
        description=(
            "Texto do segmento reescrito com fonemas em português do Brasil para "
            "nomes/palavras não brasileiras. Se não houver nada a ajustar, "
            "deixe igual ao texto original."
        )
    )
    dict_fonema: Dict[str, str] = Field(
        description=(
            "Dicionário de mapeamentos para este segmento: "
            '{"forma_original": "forma_fonética_ptbr", ...}. '
            "Use SEMPRE a MESMA forma original usada no texto."
        )
    )

class FonemasParte(BaseModel):
    linhas: List[LinhaFonema] = Field(
        description=(
            "Lista de linhas com possíveis ajustes de fonema para esta parte. "
            "Inclua todos os segmentos da parte; quando não houver ajustes, "
            "texto_fonema = texto e dict_fonema pode ser vazio."
        )
    )

fonema_parser = JsonOutputParser(pydantic_object=FonemasParte)

FONEMA_ORIENTACOES = """
Você está ajudando a adaptar um conto para audiolivro em português do Brasil.

Receberá:
- Um resumo curto do conto.
- Um dicionário de fonemas JÁ DEFINIDOS até agora (de partes anteriores), no formato:
  palavra_original -> forma_fonética_ptbr
- Os segmentos de APENAS UMA PARTE, cada um com:
  - ordem,
  - canal,
  - texto.

Sua tarefa nesta parte:
1) Identificar palavras NÃO brasileiras (nomes próprios estrangeiros, termos germânicos,
   islandeses, etc.) que podem ser difíceis de pronunciar em pt-BR.
2) Propor uma forma FONÉTICA simples em português do Brasil, por exemplo:
   - "Saemund" -> "Zêmun"
   - "Weisen" -> "Váizen"
   - "Jon" -> "Dion"
3) Reescrever o texto de cada segmento substituindo essas palavras pela forma fonética.
4) Devolver, para cada segmento:
   - ordem,
   - texto original (texto),
   - texto_fonema (com substituições),
   - dict_fonema: {"original": "fonema", ...} APENAS para as palavras ajustadas.

Regras importantes:
- NÃO altere palavras comuns em português.
- NÃO invente significado diferente; apenas facilite a pronúncia.
- Se uma palavra já existir no dicionário de fonemas prévios, use EXATAMENTE a MESMA
  forma fonética (não mude).
- Evite fonemas muito complicados; simplifique se necessário.
- Se um segmento não tiver nenhuma palavra estrangeira relevante, deixe:
  - texto_fonema igual ao texto original,
  - dict_fonema vazio ({}).
"""

FONEMA_SYSTEM_PROMPT = f"""
{FONEMA_ORIENTACOES}

Responda SEMPRE em JSON válido exatamente no formato abaixo.

{fonema_parser.get_format_instructions()}
"""

FONEMA_HUMAN_PROMPT = """
RESUMO CURTO DO CONTO:
{resumo_curto}

DICIONÁRIO DE FONEMAS JÁ DEFINIDOS (partes anteriores):
{dict_fonema_prev}

SEGMENTOS DESTA PARTE (em ordem, um por linha):
{segmentos_formatados}
"""


