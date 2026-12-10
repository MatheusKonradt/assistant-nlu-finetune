"""Training and test sentences for the joint model (its intent, slots and split heads). Portuguese only (BERTimbau is a Portuguese model).

- generate(): sentence frames filled with entities. The spans come from the frames, so the labels are free.
  Two entity pools: TRAIN (used to train) and NEW (never seen in training). Same frames, other words.
- REAL: sentences written by hand with other phrasings, typos and no accents. This is the test that looks most like a user.
- Slots: ITEM (one product), QTY ("2 kg"), LIST (only the list name: "compras" in "lista de compras", nothing for "a lista"),
  TIME, TASK (what to remember), NOTE (the text of a note).
- Intents: the five above plus "other" (small talk, calendar, and two commands in one sentence). "other" has no slots:
  the slots head learns from the other five and is used only when the intent is not "other".
"""

import random
import re
import unicodedata

from nlu.shared.words import Span, locate, words

POOLS = {
    "train": {
        "items": ['leite', 'ovos', 'pão', 'café', 'arroz', 'feijão', 'macarrão', 'molho de tomate', 'queijo', 'presunto', 'manteiga', 'açúcar', 'sal', 'azeite', 'farinha', 'banana', 'maçã', 'laranja', 'tomate', 'cebola', 'alho', 'batata', 'cenoura', 'frango', 'carne moída', 'peixe', 'sabão em pó', 'detergente', 'papel higiênico', 'shampoo', 'pasta de dente', 'sabonete', 'ração', 'suco de laranja', 'refrigerante', 'cerveja', 'iogurte', 'bolacha', 'biscoito', 'chocolate', 'água sanitária', 'esponja', 'amaciante', 'leite de coco', 'milho', 'abacate', 'mamão', 'alface'],
        "quant": ['2 kg', 'um litro', 'três pacotes', 'meia dúzia', 'uma caixa', '500 g', 'duas garrafas', '10 unidades', '4 pacotes', '2 litros', '5 latas', '3 caixas', '1 kg', '6 garrafas', '2 dúzias', '8 unidades'],
        "lists": [('de', 'compras'), ('do', 'mercado'), ('da', 'feira'), ('da', 'farmácia'), ('da', 'festa'), ('de', 'compras da casa'), ('da', 'casa'), ('do', 'supermercado'), ('de', 'limpeza'), ('do', 'sacolão'), ('da', 'semana'), ('do', 'mês')],
        "times": ['amanhã', 'amanhã às nove', 'hoje às 18h', 'em dez minutos', 'daqui a uma hora', 'na sexta', 'segunda de manhã', 'às sete da noite', 'depois do almoço', 'no domingo às 10', 'daqui a meia hora', 'daqui a três dias', 'daqui a 20 minutos', 'daqui a uma semana', 'dentro de duas semanas', 'amanhã à tarde', 'toda segunda às 9', 'no dia 20'],
        "tasks": ['ligar para o dentista', 'pagar a conta de luz', 'tomar o remédio', 'buscar as crianças na escola', 'regar as plantas', 'tirar o lixo', 'enviar o relatório', 'ligar pra minha mãe', 'renovar o seguro', 'marcar o veterinário',
                  # a task that looks like a list command: the reminder verb decides the intent, not the words after it
                  'adicionar leite na lista de compras', 'colocar ovos na lista do mercado', 'anotar café na lista', 'incluir arroz na lista da semana', 'atualizar a lista de compras', 'conferir a lista do mercado'],
        "notes": ['ideias para a festa', 'senha do wifi', 'o encanador vem sexta', 'comprar presente para a Ana', 'reunião às três', 'trocar a lâmpada da sala', 'aniversário do João dia 12', 'pedir orçamento da reforma',
                  'ligar para o contador', 'pagar o seguro do carro', 'código do portão 4321', 'trocar o pneu do carro', 'levar o cachorro no veterinário', 'vovó faz aniversário dia 20', 'comprar ingredientes do bolo', 'reunião com o síndico quinta', 'telefone do eletricista', 'devolver a furadeira do vizinho', 'assinar o contrato', 'revisar o relatório de vendas', 'ideias para o fim de semana', 'receita de lasanha', 'conta de água vence dia 10', 'buscar a encomenda no correio', 'o carro vai na revisão em março', 'limpar a caixa d\'água', 'levar as crianças ao parque', 'endereço do restaurante', 'renovar a carteira de motorista', 'fazer backup do computador',
                  'a senha do wifi mudou', 'o boleto do condomínio venceu', 'a consulta é às 15h', 'os pneus precisam de calibragem', 'a reunião de pais é terça', 'o filtro da geladeira vence em maio', 'a diarista vem quinta', 'as chaves ficaram na portaria', 'o aluguel sobe em março', 'a internet cai de noite', 'o plano de saúde renova dia 5', 'o notebook precisa de conserto', 'a máquina de lavar está vazando', 'o síndico quer falar com a gente'],
        # only for "other" sentences (plain text, no slots)
        "rooms": ['da sala', 'do quarto', 'da cozinha', 'do banheiro', 'da garagem'],
        "places": ['em São Paulo', 'no Rio', 'em Curitiba', 'aqui', 'em Lisboa'],
        "music": ['rock dos anos 80', 'jazz', 'bossa nova', 'a playlist de treino', 'um samba'],
        "countries": ['da Argentina', 'do Japão', 'da Austrália', 'do Canadá'],
        "words": ['obrigado', 'bom dia', 'saudade', 'até logo'],
        "events": ['reunião com o João', 'consulta no dentista', 'almoço com a família', 'aula de inglês'],
        # reminder verbs that are not reminders: "me chama de João", "me avisa quando o jogo começar", "me avisa se chover"
        "names": ['João', 'Maria', 'Paulo', 'Ana', 'Pedro', 'Carla', 'Zé', 'Lu'],
        "whens": ['o jogo começar', 'o pedido chegar', 'o preço do dólar baixar', 'a Ana responder', 'o voo atrasar', 'a fatura fechar', 'o João chegar em casa', 'o filme sair'],
        "conds": ['chover', 'esfriar', 'o trânsito piorar', 'o estoque acabar', 'o preço subir', 'o aeroporto fechar'],
    },
    "new": {
        "items": ['massa', 'fermento', 'pimenta', 'vinagre', 'uva', 'melancia', 'pepino', 'desinfetante', 'fralda', 'lenço umedecido', 'ketchup', 'maionese', 'aveia', 'granola', 'tapioca', 'requeijão', 'pão de queijo', 'sorvete', 'vassoura', 'saco de lixo', 'pilha', 'lâmpada', 'cotonete', 'escova de dente'],
        "quant": ['3 kg', 'dois litros', 'um pacote', 'uma dúzia', 'duas caixas', '250 g', 'quatro latas', '6 unidades'],
        "lists": [('da', 'padaria'), ('do', 'açougue'), ('de', 'natal'), ('da', 'obra'), ('do', 'churrasco'), ('de', 'material de limpeza')],
        "times": ['quinta às 15h', 'à meia-noite', 'em duas horas', 'no sábado de manhã', 'amanhã cedo', 'dia 15', 'às 8h30', 'hoje à noite', 'daqui a 45 minutos', 'dentro de uma hora'],
        "tasks": ['levar o carro na oficina', 'agendar o dentista', 'devolver o livro', 'pagar o condomínio', 'molhar a horta', 'trocar o filtro', 'comprar pão', 'ligar pro João',
                  'adicionar massa na lista de compras', 'colocar pilha na lista da obra', 'incluir sorvete na lista do churrasco', 'montar a lista de natal'],
        "notes": ['trocar o filtro de água', 'o gás acabou', 'ideias de presente para o pai', 'reunião mudou para quinta', 'levar o guarda-chuva', 'a chave está com a vizinha', 'o carro está na oficina', 'os documentos estão na gaveta'],
        "rooms": ['do escritório', 'da varanda', 'da lavanderia'],
        "places": ['em Porto Alegre', 'em Recife', 'em Berlim'],
        "music": ['funk', 'música clássica', 'um pagode'],
        "countries": ['do Chile', 'da Itália', 'do México'],
        "words": ['por favor', 'boa noite', 'de nada'],
        "events": ['almoço com a Ana', 'reunião de pais', 'treino de futebol'],
        "names": ['Lucas', 'Fernanda', 'Rafa'],
        "whens": ['o pagamento cair', 'a loja abrir', 'o trem atrasar'],
        "conds": ['nevar', 'o gás acabar', 'o preço cair'],
    },
}

# {ITEM} one item, {ITEMS} one to three items, {QITEM} an item with a quantity, {LIST} "lista" or "lista de X",
# {TIME}, {TASK}, {NOTE}. Only in "other": {NAME} {WHEN} {COND} {ROOM} {PLACE} {MUSIC} {COUNTRY} {WORD} {EVENT} {A} {B} (plain text, no span).
FRAMES = {
    "add_items": [
        'adiciona {ITEMS} na {LIST}', 'coloca {ITEMS} na {LIST}', 'põe {ITEMS} na {LIST}', 'bota {ITEM} na {LIST}',
        'anota aí {ITEMS} pra comprar', 'inclui {ITEM} na minha {LIST}', 'preciso comprar {ITEMS}',
        'faltou {ITEM}, coloca na lista', 'acabou {ITEM}, anota na lista', '{LIST}: {ITEMS}',
        'manda {ITEMS} pra {LIST}', 'inclua {QITEM} na {LIST}', 'queria adicionar {ITEMS} na {LIST}',
        'dá pra colocar {ITEM} na {LIST}?', 'joga {ITEM} na {LIST}', '{ITEMS} na {LIST}, por favor',
        'pode adicionar {ITEMS} à {LIST}?', 'registra {ITEM} na {LIST}', 'adicione {QITEM} à {LIST}',
        'ei, coloca {ITEM} na {LIST} pra mim', 'precisamos de {ITEMS}, anota na lista',
        'coloca {QITEM} na {LIST}', 'preciso comprar {QITEM}', 'anota {QITEM} na {LIST}', 'bota {QITEM} na {LIST}',
    ],
    "remove_items": [
        'tira {ITEM} da {LIST}', 'remove {ITEMS} da {LIST}', 'apaga {ITEM} da {LIST}', 'já comprei {ITEM}, pode riscar',
        'risca {ITEM} da {LIST}', 'não preciso mais de {ITEM}, tira da lista', 'exclui {ITEMS} da minha {LIST}',
        'cancela {ITEM} da {LIST}', 'pode tirar {ITEM} da lista, por favor',
    ],
    "show_list": [
        'o que tem na {LIST}', 'me lê a {LIST}', 'mostra a {LIST}', 'tem {ITEM} na lista?', 'quais itens estão na {LIST}',
        'ver minha {LIST}', 'tem {ITEM} na {LIST}?', 'me mostra o que tem na {LIST}', 'quero ver a {LIST}',
    ],
    "set_reminder": [
        'me lembra de {TASK} {TIME}', 'cria um lembrete: {TASK} {TIME}', 'me avisa {TIME} pra {TASK}',
        'não me deixa esquecer de {TASK} {TIME}', 'lembrete {TIME}: {TASK}', 'me lembra {TIME} de {TASK}',
        '{TIME} me lembra de {TASK}', '{TIME}, me avisa pra {TASK}', '{TIME} cria um lembrete: {TASK}', '{TIME} não me deixa esquecer de {TASK}',
        # other verbs, with a task
        'me alerta {TIME} pra {TASK}', 'me alerta de {TASK} {TIME}', 'me chama {TIME} pra {TASK}', 'me chama pra {TASK} {TIME}',
        'me avisa pra {TASK} {TIME}', 'cria um lembrete pra {TASK} {TIME}', 'cria um lembrete para {TASK} {TIME}',
        # no task: only a time
        'me alerta {TIME}', 'me avisa {TIME}', 'me chama {TIME}', 'me lembra {TIME}', 'cria um lembrete pra {TIME}', 'lembrete {TIME}',
        'me avisa {TIME}, por favor', 'me alerta {TIME}, por favor', 'me chama {TIME}, por favor',
    ],
    "create_note": [
        'cria uma nota: {NOTE}', 'cola um post-it: {NOTE}', 'anota no quadro {NOTE}', 'escreve no mural: {NOTE}',
        'novo post-it com {NOTE}', 'faz um post-it: {NOTE}', 'deixa uma nota no quadro: {NOTE}', 'anota no mural que {NOTE}',
    ],
    # small talk and calendar. Two commands in one sentence are built in generate().
    "other": [
        'que horas são', 'como está o tempo {PLACE}', 'toca {MUSIC}', 'acende a luz {ROOM}', 'desliga a luz {ROOM}',
        'quanto é {A} vezes {B}', 'me conta uma piada', 'qual a capital {COUNTRY}', 'quanto custa {ITEM} hoje',
        'traduz {WORD} pra inglês', 'me fala as notícias', 'quem ganhou o jogo ontem',
        'marca {EVENT} {TIME} na agenda', 'o que tenho na agenda {TIME}', 'agenda {EVENT} {TIME}',
        # the reminder verbs, but not a reminder: a name, or a request that waits for an event (another feature)
        'me chama de {NAME}', 'pode me chamar de {NAME}', 'me chama de {NAME} daqui pra frente',
        'me avisa quando {WHEN}', 'me alerta quando {WHEN}', 'me chama quando {WHEN}',
        'me avisa se {COND}', 'me alerta se {COND}', 'me avisa se {COND} {TIME}',
    ],
}
# Share of each intent in a generated set. Some intents have few distinct sentences, so the set is built per intent, not by random draws.
WEIGHTS = {"add_items": 36, "remove_items": 15, "show_list": 8, "set_reminder": 18, "create_note": 10, "other": 36}
PLAIN = {"NAME": "names", "WHEN": "whens", "COND": "conds", "ROOM": "rooms", "PLACE": "places", "MUSIC": "music", "COUNTRY": "countries", "WORD": "words", "EVENT": "events"}
JOINERS = [' e ', ', depois ', ' e também ', ', ', ' e depois ', ' e aí ']  # between two commands in one sentence
COMMAND_INTENTS = ["add_items", "remove_items", "show_list", "set_reminder", "create_note"]

ARTICLE_RATE = 0.4  # share of item mentions that come with an article: "tira o leite da lista"
FEMININE = {"alface", "ração", "maionese", "carne"}  # nouns that the ending rule gets wrong
CONTRACTED = {"o": "do", "a": "da", "os": "dos", "as": "das"}  # "de" + article


def article(item: str) -> str:
    """The definite article of an item: o, a, os, as. The first word decides: a plural ends in s, a feminine noun in a or ã."""
    word = item.split()[0]
    plural = word.endswith("s")
    stem = word[:-1] if plural else word
    feminine = stem.endswith(("a", "ã")) or stem in FEMININE
    return ("as" if plural else "a") if feminine else ("os" if plural else "o")


PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _fill(frame: str, pool: dict, r: random.Random) -> tuple[str, list[Span]]:
    text = ""
    spans: list[Span] = []

    def add(piece: str, kind: str | None = None) -> None:
        nonlocal text
        if kind:
            spans.append((kind, len(text), len(text) + len(piece)))
        text += piece

    def add_article(item: str) -> None:
        """The article is a word of its own, outside the span. After "de" it fuses with it: "de o leite" is "do leite"."""
        nonlocal text
        art = article(item)
        text = text[:-3] + CONTRACTED[art] + " " if text.endswith(" de ") else text + art + " "

    def items() -> None:
        chosen = r.sample(pool["items"], r.choice([1, 1, 2, 3]))
        with_article = r.random() < ARTICLE_RATE  # all the items of the sentence, or none: "o leite e o pão"
        for i, item in enumerate(chosen):
            if i:
                add(" e " if i == len(chosen) - 1 else ", ")
            if with_article:
                add_article(item)
            add(item, "ITEM")

    pos = 0
    for m in PLACEHOLDER.finditer(frame):
        add(frame[pos:m.start()])
        name = m.group(1)
        if name == "ITEM":
            item = r.choice(pool["items"])
            if r.random() < ARTICLE_RATE:
                add_article(item)
            add(item, "ITEM")
        elif name == "ITEMS":
            items()
        elif name == "QITEM":
            add(r.choice(pool["quant"]), "QTY")
            add(" de ")
            add(r.choice(pool["items"]), "ITEM")
        elif name == "LIST":
            add("lista")
            if r.random() > 0.25:
                prep, list_name = r.choice(pool["lists"])
                add(f" {prep} ")
                add(list_name, "LIST")
        elif name == "TIME":
            add(r.choice(pool["times"]), "TIME")
        elif name == "TASK":
            add(r.choice(pool["tasks"]), "TASK")
        elif name == "NOTE":
            add(r.choice(pool["notes"]), "NOTE")
        elif name in PLAIN:
            add(r.choice(pool[PLAIN[name]]))
        elif name in ("A", "B"):
            add(str(r.randint(2, 19)))
        else:
            raise ValueError(f"unknown placeholder {name}")
        pos = m.end()
    add(frame[pos:])
    return text, spans


def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).lower().strip()


def _multi(pool: str, r: random.Random, k: int) -> tuple[str, list[Span]]:
    """k commands in one sentence. The spans are CMD: the first word of every command (the words where a new command starts)."""
    text, spans = "", []
    for n in range(k):
        # a note takes the rest of the sentence as its text, so it can only be the last command
        intent = r.choice(COMMAND_INTENTS if n == k - 1 else COMMAND_INTENTS[:-1])
        # no "ei," at the start, and no question mark in the middle of the sentence
        frames = [f for f in FRAMES[intent] if not f.startswith("ei,") and (n == k - 1 or not f.endswith("?"))]
        clause = _fill(r.choice(frames), POOLS[pool], r)[0]
        if n:
            text += r.choice(JOINERS)
        _, a, b = words(clause)[0]
        spans.append(("CMD", len(text) + a, len(text) + b))
        text += clause
    return text, spans


def generate(n: int, pool: str, seed: int, avoid: set[str] | None = None) -> list[tuple[str, list[Span], str]]:
    """About n unique sentences as (text, spans, intent), split between the intents by WEIGHTS. For "other" the spans are empty.
    `avoid` holds folded sentences to leave out. An intent with fewer distinct sentences than its share gives fewer."""
    r = random.Random(seed)
    seen = set(avoid or ())
    out: list[tuple[str, list[Span], str]] = []
    for intent, weight in WEIGHTS.items():
        want = round(n * weight / sum(WEIGHTS.values()))
        got = tries = 0
        while got < want and tries < want * 50:
            tries += 1
            if intent == "other" and r.random() < 0.35:
                # two or three commands in one sentence: the intent model says "other", and the split model takes over
                text, spans = _multi(pool, r, r.choice([2, 2, 2, 3]))[0], []
            else:
                text, spans = _fill(r.choice(FRAMES[intent]), POOLS[pool], r)
                if intent == "other":
                    spans = []  # "quanto custa leite hoje" has an item word, but it is not a slot of any command
            key = fold(text)
            if key in seen:
                continue
            seen.add(key)
            out.append((text, spans, intent))
            got += 1
    r.shuffle(out)
    return out


# Written by hand. Other phrasings, informal speech, no accents. Values are in order of appearance.
_REAL: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("add_items", "adicione massa na lista de compras", [("ITEM", "massa"), ("LIST", "compras")]),
    ("add_items", "bota aí pão e leite na lista do mercado", [("ITEM", "pão"), ("ITEM", "leite"), ("LIST", "mercado")]),
    ("add_items", "coloca 3 pacotes de macarrão na lista", [("QTY", "3 pacotes"), ("ITEM", "macarrão")]),
    ("add_items", "preciso de detergente e esponja", [("ITEM", "detergente"), ("ITEM", "esponja")]),
    ("add_items", "acabou o café, anota na lista", [("ITEM", "café")]),
    ("add_items", "inclui duas garrafas de vinho na lista da festa", [("QTY", "duas garrafas"), ("ITEM", "vinho"), ("LIST", "festa")]),
    ("add_items", "adicionar ovos, bacon e queijo à lista de compras", [("ITEM", "ovos"), ("ITEM", "bacon"), ("ITEM", "queijo"), ("LIST", "compras")]),
    ("add_items", "pode colocar fermento na lista de compras da casa por favor", [("ITEM", "fermento"), ("LIST", "compras da casa")]),
    ("add_items", "anota 2 kg de arroz", [("QTY", "2 kg"), ("ITEM", "arroz")]),
    ("add_items", "põe sorvete de chocolate na lista da sobremesa", [("ITEM", "sorvete de chocolate"), ("LIST", "sobremesa")]),
    ("add_items", "adiciona papel toalha na minha lista", [("ITEM", "papel toalha")]),
    ("add_items", "coloca uma dúzia de ovos na lista do mercado", [("QTY", "uma dúzia"), ("ITEM", "ovos"), ("LIST", "mercado")]),
    ("add_items", "bota ai pao e leite na lista do mercado", [("ITEM", "pao"), ("ITEM", "leite"), ("LIST", "mercado")]),
    ("add_items", "adicione 500 g de queijo ralado na lista de compras", [("QTY", "500 g"), ("ITEM", "queijo ralado"), ("LIST", "compras")]),
    ("add_items", "faltou sal e pimenta, coloca na lista", [("ITEM", "sal"), ("ITEM", "pimenta")]),
    ("add_items", "vê se coloca shampoo e condicionador na lista da farmácia", [("ITEM", "shampoo"), ("ITEM", "condicionador"), ("LIST", "farmácia")]),
    ("add_items", "adiciona na lista de compras: pilha, lâmpada e fita adesiva", [("LIST", "compras"), ("ITEM", "pilha"), ("ITEM", "lâmpada"), ("ITEM", "fita adesiva")]),
    ("add_items", "coloca banana na lista", [("ITEM", "banana")]),
    ("add_items", "adiciona leite e ovos na lista de compra", [("ITEM", "leite"), ("ITEM", "ovos"), ("LIST", "compra")]),
    ("add_items", "poe cafe na lista do mercado", [("ITEM", "cafe"), ("LIST", "mercado")]),
    ("remove_items", "tira massa da lista de compras", [("ITEM", "massa"), ("LIST", "compras")]),
    ("remove_items", "já comprei o leite, pode riscar da lista", [("ITEM", "leite")]),
    ("remove_items", "remove ovos e bacon da lista do mercado", [("ITEM", "ovos"), ("ITEM", "bacon"), ("LIST", "mercado")]),
    ("remove_items", "apaga a cebola da lista", [("ITEM", "cebola")]),
    ("remove_items", "não preciso mais de detergente, tira da lista da casa", [("ITEM", "detergente"), ("LIST", "casa")]),
    ("remove_items", "exclui batata da lista de compras", [("ITEM", "batata"), ("LIST", "compras")]),
    ("remove_items", "risca o café e o açúcar da lista", [("ITEM", "café"), ("ITEM", "açúcar")]),
    ("remove_items", "pode tirar o fermento da lista da padaria", [("ITEM", "fermento"), ("LIST", "padaria")]),
    ("remove_items", "tira cafe da lista", [("ITEM", "cafe")]),
    ("show_list", "o que tem na lista de compras", [("LIST", "compras")]),
    ("show_list", "mostra a lista do mercado", [("LIST", "mercado")]),
    ("show_list", "me lê a lista da farmácia", [("LIST", "farmácia")]),
    ("show_list", "tem leite na lista?", [("ITEM", "leite")]),
    ("show_list", "quais itens estão na lista da festa", [("LIST", "festa")]),
    ("show_list", "ver a minha lista", []),
    ("show_list", "o que falta na lista do churrasco", [("LIST", "churrasco")]),
    ("show_list", "tem massa na lista de compras?", [("ITEM", "massa"), ("LIST", "compras")]),
    ("show_list", "mostra a lista de compras", [("LIST", "compras")]),
    ("set_reminder", "me lembra amanhã às 7 de buscar o carro na oficina", [("TIME", "amanhã às 7"), ("TASK", "buscar o carro na oficina")]),
    ("set_reminder", "me avisa em 15 minutos pra desligar o forno", [("TIME", "em 15 minutos"), ("TASK", "desligar o forno")]),
    ("set_reminder", "cria um lembrete pra pagar o iptu na sexta", [("TASK", "pagar o iptu"), ("TIME", "na sexta")]),
    ("set_reminder", "lembrete: reunião com a Ana hoje às 14h", [("TASK", "reunião com a Ana"), ("TIME", "hoje às 14h")]),
    ("set_reminder", "não me deixa esquecer de tomar vitamina todo dia às 8", [("TASK", "tomar vitamina"), ("TIME", "todo dia às 8")]),
    ("set_reminder", "me lembra de comprar pão amanhã cedo", [("TASK", "comprar pão"), ("TIME", "amanhã cedo")]),
    ("set_reminder", "me lembra de adicionar pao na lista de compras amanhã", [("TASK", "adicionar pao na lista de compras"), ("TIME", "amanhã")]),
    ("set_reminder", "me lembre de levar o cachorro no veterinário no sábado de manhã", [("TASK", "levar o cachorro no veterinário"), ("TIME", "no sábado de manhã")]),
    ("set_reminder", "daqui a duas horas me lembra de ligar pro João", [("TIME", "daqui a duas horas"), ("TASK", "ligar pro João")]),
    ("set_reminder", "me avisa às 18h30 de regar as plantas", [("TIME", "às 18h30"), ("TASK", "regar as plantas")]),
    ("set_reminder", "lembra de pagar o aluguel dia 5", [("TASK", "pagar o aluguel"), ("TIME", "dia 5")]),
    ("set_reminder", "me lembra de mandar o relatório hoje à noite", [("TASK", "mandar o relatório"), ("TIME", "hoje à noite")]),
    ("set_reminder", "me lembra de ligar pro dentista amanha as 9", [("TASK", "ligar pro dentista"), ("TIME", "amanha as 9")]),
    ("create_note", "novo post-it: pagar iptu", [("NOTE", "pagar iptu")]),
    ("create_note", "cola um post-it com o número do encanador", [("NOTE", "o número do encanador")]),
    ("create_note", "anota no quadro que a reunião mudou pra quinta", [("NOTE", "a reunião mudou pra quinta")]),
    ("create_note", "cria uma nota: ideias de presente para o pai", [("NOTE", "ideias de presente para o pai")]),
    ("create_note", "escreve no mural: trocar o filtro de água", [("NOTE", "trocar o filtro de água")]),
    ("create_note", "deixa uma nota no quadro: o gás acabou", [("NOTE", "o gás acabou")]),
    ("create_note", "nota: o aniversário da vovó é dia 12", [("NOTE", "o aniversário da vovó é dia 12")]),
    ("remove_items", "tira o leite da lista", [("ITEM", "leite")]),
    ("add_items", "coloca os ovos e a manteiga na lista de compras", [("ITEM", "ovos"), ("ITEM", "manteiga"), ("LIST", "compras")]),
    ("add_items", "põe as bananas na lista do mercado", [("ITEM", "bananas"), ("LIST", "mercado")]),
    ("remove_items", "apaga o pão e o queijo da lista", [("ITEM", "pão"), ("ITEM", "queijo")]),
    ("remove_items", "não preciso mais do café, tira da lista", [("ITEM", "café")]),
    ("show_list", "tem o arroz na lista de compras?", [("ITEM", "arroz"), ("LIST", "compras")]),
    ("add_items", "adiciona a água sanitária na lista da casa", [("ITEM", "água sanitária"), ("LIST", "casa")]),
    ("add_items", "preciso comprar o detergente e a esponja", [("ITEM", "detergente"), ("ITEM", "esponja")]),
    # written before the fixes of the 3 known failures, with other words, to test them without tuning on the same sentences
    ("create_note", "anota no quadro o boleto vence sexta", [("NOTE", "o boleto vence sexta")]),
    ("create_note", "cola um post-it com a lista de convidados", [("NOTE", "a lista de convidados")]),
    ("create_note", "novo post-it: o dentista ligou de manhã", [("NOTE", "o dentista ligou de manhã")]),
    ("set_reminder", "daqui a quarenta minutos me avisa pra tirar a roupa", [("TIME", "daqui a quarenta minutos"), ("TASK", "tirar a roupa")]),
    ("set_reminder", "daqui a três horas me lembra de ligar pro banco", [("TIME", "daqui a três horas"), ("TASK", "ligar pro banco")]),
    ("set_reminder", "depois de amanhã me lembra de renovar a cnh", [("TIME", "depois de amanhã"), ("TASK", "renovar a cnh")]),
    ("add_items", "adiciona 5 pacotes de café na lista", [("QTY", "5 pacotes"), ("ITEM", "café")]),
    ("add_items", "preciso comprar 2 caixas de leite", [("QTY", "2 caixas"), ("ITEM", "leite")]),
    ("add_items", "bota 3 garrafas de água na lista do mercado", [("QTY", "3 garrafas"), ("ITEM", "água"), ("LIST", "mercado")]),
    # your sentences (the second one has no task: a reminder with only a time)
    ("set_reminder", "me lembra da tirar a coca cola do freezer em duas horas", [("TASK", "tirar a coca cola do freezer"), ("TIME", "em duas horas")]),
    ("set_reminder", "me alerta em 15 minutos", [("TIME", "em 15 minutos")]),
    ("set_reminder", "cria um lembrete para levar o carro na oficina dia 21 de dezembro", [("TASK", "levar o carro na oficina"), ("TIME", "dia 21 de dezembro")]),
    ("add_items", "Adicione pão, presunto e queijo na lista de compras", [("ITEM", "pão"), ("ITEM", "presunto"), ("ITEM", "queijo"), ("LIST", "compras")]),
    # written before the fix for reminders without a task, with other words
    ("set_reminder", "me avisa daqui a dez minutos", [("TIME", "daqui a dez minutos")]),
    ("set_reminder", "me chama amanhã às 6", [("TIME", "amanhã às 6")]),
    ("set_reminder", "cria um lembrete para daqui a uma hora", [("TIME", "daqui a uma hora")]),
    ("set_reminder", "me alerta às 14h30", [("TIME", "às 14h30")]),
    ("set_reminder", "me avisa na sexta de manhã", [("TIME", "na sexta de manhã")]),
    # negatives for the reminder verbs. The first three failed in a probe, the other five were written before the fix.
    ("other", "me chama de João", []),
    ("other", "me avisa se chover amanhã", []),
    ("other", "me avisa quando o jogo começar", []),
    ("other", "pode me chamar de Beto", []),
    ("other", "me avisa quando o ônibus chegar", []),
    ("other", "me alerta se o dólar subir", []),
    ("other", "me chama de doutor", []),
    ("other", "me avisa se der ruim amanhã", []),
    # a reminder with a task and no time: the app asks when
    ("set_reminder", "me lembra de comprar pão", [("TASK", "comprar pão")]),
    ("set_reminder", "não me deixa esquecer de ligar pro dentista", [("TASK", "ligar pro dentista")]),
    # notes that start with an article (the model sometimes drops it), and a note with no text
    ("create_note", "cola um post-it com a chave do carro", [("NOTE", "a chave do carro")]),
    ("create_note", "anota no quadro a reunião foi adiada", [("NOTE", "a reunião foi adiada")]),
    ("create_note", "cria uma nota: o encanador volta amanhã", [("NOTE", "o encanador volta amanhã")]),
    ("create_note", "faz um post-it com os horários da aula", [("NOTE", "os horários da aula")]),
    ("create_note", "cria uma nota", []),
    ("other", "que horas são agora", []),
    ("other", "qual a previsão do tempo pra amanhã", []),
    ("other", "toca uma música calma", []),
    ("other", "apaga a luz do quarto", []),
    ("other", "quanto é 7 vezes 8", []),
    ("other", "marca dentista na agenda quinta às 15h", []),
    ("other", "o que tenho na agenda hoje", []),
    ("other", "adiciona leite na lista e me lembra de pagar a conta amanhã", []),
    ("other", "tira o pão da lista e mostra a lista", []),
    ("other", "liga a tv da sala", []),
    ("other", "qual a capital da Noruega", []),
    ("other", "como se diz obrigado em francês", []),
    ("other", "quem foi Santos Dumont", []),
    ("other", "oi, tudo bem?", []),
]

REAL: list[tuple[str, list[Span], str]] = [(t, locate(t, s), i) for i, t, s in _REAL]


def splits(n_train: int = 3000, n_new: int = 400, seed: int = 7):
    """(train, unseen_entities, real). Nothing in train appears in the other two, and the new-entity set repeats nothing from the real set."""
    real_keys = {fold(t) for t, _, _ in REAL}
    train = generate(n_train, "train", seed, avoid=real_keys)
    train_keys = {fold(t) for t, _, _ in train}
    new = generate(n_new, "new", seed + 1, avoid=real_keys | train_keys)
    return train, new, REAL


# --- the split model: where does a new command start? -----------------------------------------------------------------------

SPLIT_SHARE = {"multi": 45, "single": 25, "none": 30}


def generate_split(n: int, pool: str, seed: int, avoid: set[str] | None = None) -> list[tuple[str, list[Span], str]]:
    """About n unique sentences as (text, CMD spans, kind). The spans mark the first word of every command.
    kind "multi": two or three commands. "single": one command. "none": small talk, calendar, requests that wait for an event."""
    r = random.Random(seed)
    seen = set(avoid or ())
    out: list[tuple[str, list[Span], str]] = []
    for kind, share in SPLIT_SHARE.items():
        want = round(n * share / sum(SPLIT_SHARE.values()))
        got = tries = 0
        while got < want and tries < want * 50:
            tries += 1
            if kind == "multi":
                text, spans = _multi(pool, r, r.choice([2, 2, 2, 3]))
            elif kind == "single":
                intent = r.choices(COMMAND_INTENTS, [WEIGHTS[i] for i in COMMAND_INTENTS])[0]
                text = _fill(r.choice(FRAMES[intent]), POOLS[pool], r)[0]
                _, a, b = words(text)[0]
                spans = [("CMD", a, b)]
            else:
                text, spans = _fill(r.choice(FRAMES["other"]), POOLS[pool], r)[0], []
            key = fold(text)
            if key in seen:
                continue
            seen.add(key)
            out.append((text, spans, kind))
            got += 1
    r.shuffle(out)
    return out


def _join(parts: list[str]) -> tuple[str, list[Span]]:
    """Clauses and joiners written in turn (clause, joiner, clause, ...) -> the sentence and a CMD span on the first word of each clause."""
    text, spans = "", []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            _, a, b = words(part)[0]
            spans.append(("CMD", len(text) + a, len(text) + b))
        text += part
    return text, spans


# Written by hand, with other words than the frames. Two or three commands; one command that has an "e" inside (it must not be cut);
# and sentences with no command of the assistant.
_SPLIT_MULTI = [
    ["adiciona leite na lista", " e ", "tira o pão"],
    ["coloca ovos na lista de compras", " e ", "me lembra de pagar a conta amanhã"],
    ["me lembra de ligar pro João às 18h", " e ", "mostra a lista do mercado"],
    ["remove café da lista", ", depois ", "adiciona chá na lista"],
    ["tira o fermento da lista", " e ", "coloca farinha"],
    ["mostra a lista da feira", " e ", "adiciona banana"],
    ["me avisa daqui a dez minutos pra desligar o forno", " e ", "cria uma nota: comprar gás"],
    ["põe sabão em pó na lista", ", ", "apaga detergente da lista", " e ", "me lembra amanhã de passar no mercado"],
    ["adiciona pão na lista de compras", " e também ", "me lembra de comprar pão amanhã"],
    ["bota arroz e feijão na lista do mercado", " e ", "tira o café"],
    ["adiciona leite na lista", " e ", "me lembra de pagar a conta"],
    ["tira o pão da lista", " e ", "mostra a lista"],
    ["apaga o açúcar da lista de compras", " e ", "coloca adoçante"],
    ["me lembra de tirar o lixo hoje às 20h", ", depois ", "adiciona sacos de lixo na lista"],
    ["mostra a lista de compras", ", ", "tira o leite", " e ", "me alerta em 15 minutos"],
]
_SPLIT_SINGLE = [
    "adiciona pão e leite na lista", "me lembra de comprar pão e ligar pro João amanhã", "tira o café e o açúcar da lista",
    "cria uma nota: comprar pão e passar no banco", "coloca ovos, leite e queijo na lista de compras",
    "me lembra de ligar pro dentista e marcar o exame amanhã",
]
_SPLIT_NONE = [
    "que horas são", "qual a previsão do tempo pra amanhã", "me chama de João", "me avisa quando o jogo começar",
    "toca jazz e acende a luz da sala", "quem foi Santos Dumont", "marca dentista na agenda quinta às 15h", "oi, tudo bem?",
]


def _real_split() -> list[tuple[str, list[Span], str]]:
    out = [(*_join(parts), "multi") for parts in _SPLIT_MULTI]
    for text in _SPLIT_SINGLE:
        _, a, b = words(text)[0]
        out.append((text, [("CMD", a, b)], "single"))
    return out + [(text, [], "none") for text in _SPLIT_NONE]


REAL_SPLIT = _real_split()


def _real_multi(n: int = 60, seed: int = 11) -> list[tuple[str, list[Span], list[tuple[str, list[Span]]]]]:
    """Sentences made of the hand-written commands of REAL joined by JOINERS. The slots of each command are known, so the whole
    result can be checked: (text, CMD spans, [(intent, slot spans), ...])."""
    r = random.Random(seed)
    usable = [(t, s, i) for t, s, i in REAL if i != "other" and not t.endswith("?")]
    not_notes = [x for x in usable if x[2] != "create_note"]  # a note takes the rest of the sentence, so it can only be the last
    out, seen = [], set()
    while len(out) < n:
        k = r.choice([2, 2, 2, 3])
        picks = [r.choice(not_notes) for _ in range(k - 1)] + [r.choice(usable)]
        if len({p[0] for p in picks}) < k:
            continue
        text, cmd, commands = "", [], []
        for j, (clause, spans, intent) in enumerate(picks):
            if j:
                text += r.choice(JOINERS)
            _, a, b = words(clause)[0]
            cmd.append(("CMD", len(text) + a, len(text) + b))
            commands.append((intent, [(k2, x + len(text), y + len(text)) for k2, x, y in spans]))
            text += clause
        if text not in seen:
            seen.add(text)
            out.append((text, cmd, commands))
    return out


REAL_MULTI = _real_multi()


def split_sets(n_train: int = 3000, n_new: int = 400, seed: int = 7):
    """(train, unseen_entities, real) for the split model. Nothing in train is in the other two."""
    avoid = {fold(t) for t, _, _ in REAL_SPLIT} | {fold(t) for t, _, _ in REAL_MULTI} | {fold(t) for t, _, _ in REAL}
    train = generate_split(n_train, "train", seed, avoid)
    new = generate_split(n_new, "new", seed + 1, avoid | {fold(t) for t, _, _ in train})
    return train, new, REAL_SPLIT


# --- the joint model: one body, three heads (intent, slots, split) ------------------------------------------------------------

JOINT_SHARE = {"single": 60, "multi": 18, "none": 22}


def generate_joint(n: int, pool: str, seed: int, avoid: set[str] | None = None) -> list[dict]:
    """About n unique rows {"text", "intent", "slots", "cmd"}. None means "unknown": the loss of that head skips it.
    single: one command, with all three labels (the intent, its slot spans, and CMD on the first word).
    multi: two or three commands: the intent is "other", the CMD spans are known, the slots are unknown.
    none: small talk, calendar, requests that wait for an event: the intent is "other", no CMD, the slots are unknown."""
    r = random.Random(seed)
    seen = set(avoid or ())
    out: list[dict] = []
    for kind, share in JOINT_SHARE.items():
        want = round(n * share / sum(JOINT_SHARE.values()))
        got = tries = 0
        while got < want and tries < want * 50:
            tries += 1
            if kind == "single":
                intent = r.choices(COMMAND_INTENTS, [WEIGHTS[i] for i in COMMAND_INTENTS])[0]
                text, slots = _fill(r.choice(FRAMES[intent]), POOLS[pool], r)
                _, a, b = words(text)[0]
                row = {"text": text, "intent": intent, "slots": slots, "cmd": [("CMD", a, b)]}
            elif kind == "multi":
                text, cmd = _multi(pool, r, r.choice([2, 2, 2, 3]))
                row = {"text": text, "intent": "other", "slots": None, "cmd": cmd}
            else:
                text = _fill(r.choice(FRAMES["other"]), POOLS[pool], r)[0]
                row = {"text": text, "intent": "other", "slots": None, "cmd": []}
            key = fold(text)
            if key in seen:
                continue
            seen.add(key)
            out.append(row)
            got += 1
    r.shuffle(out)
    return out


def joint_train(n: int = 3600, seed: int = 7) -> list[dict]:
    """The training rows of the joint model. No sentence of any test set is in it."""
    avoid = {fold(t) for t, _, _ in REAL} | {fold(t) for t, _, _ in REAL_SPLIT} | {fold(t) for t, _, _ in REAL_MULTI}
    avoid |= {fold(t) for t, _, _ in splits()[1]} | {fold(t) for t, _, _ in split_sets()[1]}
    return generate_joint(n, "train", seed, avoid)
