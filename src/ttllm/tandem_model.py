import copy
import json
import re
import unicodedata
from transformers import PreTrainedModel, PretrainedConfig, AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoModel, GenerationConfig
import torch
from typing import Callable, Dict, Optional, List
import concurrent.futures
from transformers.generation.utils import GenerateDecoderOnlyOutput
from dataclasses import dataclass
import os
import torch.nn as nn
import nltk
from nltk.corpus import wordnet as wn
import inflect

###################################################################
# Prefix functions
###################################################################

def neuralmagic_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    batch_size = input_ids.shape[0]
    bos_token_id = tokenizer.bos_token_id

    # Add a start token to the end of each sequence, assuming all sequences are left-padded.
    bos_tensor = torch.full((batch_size, 1), bos_token_id, device=input_ids.device)
    input_ids = torch.cat((input_ids, bos_tensor), dim=1)

    attn_mask = (input_ids != tokenizer.pad_token_id)
    
    return input_ids, attn_mask


# Don't use this function directly; it's only invoked by other prefix functions.
# If a bottleneck, this method could be sped up by not decoding and then re-encoding, but by generating the tensor
# for the system prompt and few-shot examples once and then simply concatenating problem_token_ids to it.
# Could also try with <2 demos.
def fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer, example_list, lang=None) -> torch.Tensor:
    device = input_ids.device
    batch_size = input_ids.shape[0]
    batch_convo_strs = []

    prompt_translations = TandemModel.PROMPT_TRANSLATIONS[lang] if lang is not None and lang != "en" else None

    for i in range(batch_size):
        problem_str = tokenizer.decode(input_ids[i], skip_special_tokens=True)  # unpad
        # The case input_ids.shape[1] == 0 is only so we can measure the length of the few-shot prefix.
        if prompt_translations and input_ids.shape[1] > 0:
            problem_str = prompt_translations[problem_str]
        convo = example_list + [{"role": "user", "content": problem_str}]
        convo_str = tokenizer.apply_chat_template(convo, add_special_tokens=False, tokenize=False)
        batch_convo_strs.append(convo_str)

    # print("@@@@@@@@@@@@@@@@@@@@@@@@ Batch conversation strings:", batch_convo_strs)

    # Left-padding is important!
    input_ids = tokenizer(batch_convo_strs, padding=True, padding_side="left", return_tensors="pt").input_ids  # repad
    input_ids = input_ids.to(device)

    attn_mask = torch.zeros_like(input_ids)

    pad_mask = (input_ids != tokenizer.pad_token_id)
    for i in range(batch_size):
        # Get indices where pad_mask is True (non-pad tokens).
        non_pad_indices = pad_mask[i].nonzero().squeeze(-1)
        # If there are any non-pad tokens, get the first one's position.
        first_token_idx = non_pad_indices[0] if non_pad_indices.numel() > 0 else input_ids.shape[1]
        # Fill the attention mask.
        attn_mask[i, first_token_idx:] = 1

    return input_ids, attn_mask

def bg_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "Ти си асистент по математическо разсъждение, специализиран в решаването на текстови задачи за начално училище. Твоята задача е да дадеш ясно, стъпка по стъпка обяснение на решението и, което е особено важно, да изведеш крайния числов отговор на отделен ред точно в следния формат:\n“#### <краен отговор>”\nкъдето <краен отговор> е численият резултат (без никакви мерни единици или допълнителни символи). Не включвай никакъв допълнителен текст или форматиране на този ред — само едно число."
                                          "⚠️ Отговаряй само на български език. Никога не използвай английски или друг език. Ако използваш английски или друг език, отговорът е невалиден. Всяка част от отговора трябва да бъде изцяло на български език."},
            # {"role": "user", "content": "Наталия продала фиби на 48 от своите приятели през април, а след това продала наполовина по-малко фиби през май. Колко фиби е продала Наталия общо през април и май?"},
            ### demo to revert from EN to other language:
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Наталия е продала 48 / 2 = 24 фиби през май.\nОбщо през април и май Наталия е продала 48 + 24 = 72 фиби.\n#### 72"},
            # {"role": "user", "content": "Уенг печели по 12 долара на час за гледане на деца. Вчера тя гледала деца само 50 минути. Колко е спечелила?"},
            # {"role": "assistant", "content": "Уенг печели 12 / 60 = 0,2 долара на минута.\nРаботейки 50 минути, тя е спечелила 0,2 x 50 = 10 долара.\n#### 10"},
            {"role": "user", "content": "Бети спестява пари за нов портфейл, който струва 100 долара. Бети има само половината от нужната сума. Родителите ѝ решили да ѝ дадат 15 долара за тази цел, а баба ѝ и дядо ѝ — два пъти повече от родителите. Колко пари още са ѝ необходими, за да си купи портфейла?"},
            {"role": "assistant", "content": "В началото Бети има само 100 / 2 = 50 долара.\nБаба ѝ и дядо ѝ ѝ дали 15 * 2 = 30 долара.\nТова означава, че на Бети ѝ трябват още 100 - 50 - 30 - 15 = 5 долара.\n#### 5"},
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="bg")

def de_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "Du bist ein deutschsprachiger Assistent für mathematisches Denken, spezialisiert auf das Lösen von Textaufgaben im Grundschulbereich. Deine Aufgabe ist es, eine klare, schrittweise Erklärung der Lösung zu geben und — was besonders wichtig ist — die endgültige numerische Antwort in genau folgendem Format auf einer separaten Zeile auszugeben:\n“#### <Endergebnis>”\nwobei <Endergebnis> das numerische Ergebnis ist (ohne Einheiten oder zusätzliche Symbole). Gib in dieser Zeile keinen weiteren Text oder Formatierungen aus — nur die einzelne Zahl."
                                          "⚠️ Antworte ausschließlich auf Deutsch. Verwende niemals Englisch oder eine andere Sprache. Wenn du Englisch oder eine andere Sprache benutzt, ist die Antwort ungültig. Jeder Teil der Antwort muss vollständig auf Deutsch sein."},
            ### demo to revert from EN to other language:
            # {"role": "user", "content": "Natalia verkaufte im April Klammern an 48 ihrer Freunde, und dann verkaufte sie im Mai nur halb so viele. Wie viele Klammern hat Natalia insgesamt im April und Mai verkauft?"},
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Natalia verkaufte im Mai 48 / 2 = 24 Klammern.\nNatalia verkaufte im April und Mai insgesamt 48 + 24 = 72 Klammern.\n#### 72"},
            # {"role": "user", "content": "Weng verdient 12 Dollar pro Stunde fürs Babysitten. Gestern hat sie nur 50 Minuten Babysitten gemacht. Wie viel hat sie verdient?"},
            # {"role": "assistant", "content": "Weng verdient 12/60 = $0,2 pro Minute.\nBei 50 Minuten Arbeit verdiente sie 0,2 x 50 = $10.\n#### 10"},
            {"role": "user", "content": "Betty spart Geld für eine neue Geldbörse, die 100 Dollar kostet. Betty hat nur die Hälfte des benötigten Geldes. Ihre Eltern haben beschlossen, ihr dafür 15 Dollar zu geben, und ihre Großeltern geben ihr doppelt so viel wie ihre Eltern. Wie viel Geld braucht Betty noch, um die Geldbörse zu kaufen?"},
            {"role": "assistant", "content": "Anfangs hat Betty nur 100 / 2 = $50.\nBettys Großeltern gaben ihr 15 * 2 = $30.\nDas bedeutet, Betty braucht noch 100 - 50 - 30 - 15 = $5.\n#### 5"},
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="de")

def en_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "You are a math reasoning assistant specialized in solving grade school math word problems. Your task is to provide a clear, step-by-step explanation of the solution and, importantly, to output the final numerical answer on a separate line in exactly the following format:\n“#### <final answer>”\nwhere <final answer> is the numerical result (without any units or extra symbols). Do not include any additional text or formatting on that final line, just a single number."},
                                        # "⚠️ Respond exclusively in XXX. Never use English or any other language. If you use the English language or any other language, the answer is invalid. Every part of the response must be entirely in XXX."
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in April and May.\n#### 72"},
            # {"role": "user", "content": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?"},
            # {"role": "assistant", "content": "Weng earns 12/60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $10.\n#### 10"},
            {"role": "user", "content": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?"},
            {"role": "assistant", "content": "In the beginning, Betty has only 100 / 2 = $50.\nBetty's grandparents gave her 15 * 2 = $30.\nThis means, Betty needs 100 - 50 - 30 - 15 = $5 more.\n#### 5"},
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="en")

def fr_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "Tu es un assistant en raisonnement mathématique spécialisé dans la résolution de problèmes de mathématiques de niveau école primaire. Ta tâche est de fournir une explication claire, étape par étape, de la solution et, ce qui est particulièrement important, de donner la réponse numérique finale sur une ligne séparée exactement dans le format suivant :\n“#### <réponse finale>”\noù <réponse finale> est le résultat numérique (sans aucune unité ni symbole supplémentaire). N'inclus aucun texte ou formatage supplémentaire sur cette ligne — seulement un nombre."
                                          "⚠️ Réponds exclusivement en français. N'utilise jamais l'anglais ni aucune autre langue. Si tu utilises l'anglais ou une autre langue, la réponse est invalide. Chaque partie de la réponse doit être entièrement en français."},
            # {"role": "user", "content": "Natalia a vendu des pinces à 48 de ses amis en avril, puis elle en a vendu moitié moins en mai. Combien de pinces Natalia a-t-elle vendues au total en avril et en mai ?"},
            ### demo to revert from EN to other language:
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Natalia a vendu 48/2 = 24 pinces en mai.\nNatalia a vendu 48+24 = 72 pinces au total en avril et en mai.\n#### 72"},
            # {"role": "user", "content": "Weng gagne 12 $ de l'heure pour faire du babysitting. Hier, elle a gardé des enfants pendant seulement 50 minutes. Combien a-t-elle gagné ?"},
            # {"role": "assistant", "content": "Weng gagne 12/60 = 0,2 $ par minute.\nEn travaillant 50 minutes, elle a gagné 0,2 x 50 = 10 $.\n#### 10"},
            {"role": "user", "content": "Betty économise de l'argent pour un nouveau portefeuille qui coûte 100 $. Betty n'a que la moitié de l'argent nécessaire. Ses parents ont décidé de lui donner 15 $ pour cet achat, et ses grands-parents deux fois plus que ses parents. Combien d'argent manque-t-il à Betty pour acheter le portefeuille ?"},
            {"role": "assistant", "content": "Au départ, Betty n'a que 100 / 2 = 50 $.\nLes grands-parents de Betty lui ont donné 15 * 2 = 30 $.\nCela signifie qu'il lui manque encore 100 - 50 - 30 - 15 = 5 $.\n#### 5"},
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="fr")

def ru_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "Ты — русскоязычный помощник по математическим рассуждениям, специализирующийся на решении текстовых задач начальной школьной математики. Твоя задача — давать чёткое, пошаговое объяснение решения и, что особенно важно, выводить окончательный числовой ответ на отдельной строке точно в следующем формате:\n“#### <окончательный ответ>”\nгде <окончательный ответ> — это числовой результат (без единиц измерения или лишних символов). Не добавляй к этой строке никакого дополнительного текста или форматирования — только одно число."
                                          "⚠️ Отвечай исключительно на русском языке. Никогда не используй английский или любой другой язык. Если ты используешь английский или другой язык, ответ считается недействительным. Каждая часть ответа должна быть полностью на русском языке."},
            ### demo to revert from EN to other language:
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Наталия продала в мае 48 / 2 = 24 заколки.\nНаталия всего продала в апреле и мае 48 + 24 = 72 заколки.\n#### 72"},
            # {"role": "user", "content": "Вэнг зарабатывает 12 долларов в час за присмотр за детьми. Вчера она присматривала всего 50 минут. Сколько она заработала?"},
            # {"role": "assistant", "content": "Вэнг зарабатывает 12/60 = 0,2 доллара в минуту.\nРаботая 50 минут, она заработала 0,2 x 50 = 10 долларов.\n#### 10"},
            {"role": "user", "content": "Бетти копит деньги на новый кошелёк, который стоит 100 долларов. У Бетти есть только половина нужной суммы. Её родители решили дать ей 15 долларов на эту покупку, а её бабушка и дедушка — в два раза больше, чем родители. Сколько денег не хватает Бетти, чтобы купить кошелёк?"},
            {"role": "assistant", "content": "В начале у Бетти было только 100 / 2 = 50 долларов.\nБабушка и дедушка Бетти дали ей 15 * 2 = 30 долларов.\nЭто значит, что Бетти нужно еще 100 - 50 - 30 - 15 = 5 долларов.\n#### 5"},
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="ru")


def sr_cyr_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "Ти си српски асистент за математичко расуђивање, специјализован за решавање текстуалних задатака из математике за основну школу. Твој задатак је да даш јасно, корак-по-корак објашњење решења и, што је посебно важно, да изведеш коначни нумерички одговор у засебном реду тачно у следећем формату:\n“#### <коначни одговор>”\nгде је <коначни одговор> бројчани резултат (без јединица или додатних симбола). Не додавај никакав додатни текст или форматирање у том реду — само један број."
                                          "⚠️ Одговарај искључиво на српском језику. Никада не користи енглески или било који други језик. Ако употребиш енглески или неки други језик, одговор је неисправан. Сваки део одговора мора бити потпуно на српском језику."},
            ### demo to revert from EN to other language:
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Наталија је у мају продала 48 / 2 = 24 сличице.\nНаталија је укупно у априлу и мају продала 48 + 24 = 72 сличице.\n#### 72"},
            # {"role": "user", "content": "Венг зарађује 12 долара по сату за чување деце. Јуче је чувала децу само 50 минута. Колико је зарадила?"},
            # {"role": "assistant", "content": "Венг зарађује 12/60 = 0,2 долара по минуту.\nРадећи 50 минута, зарадио је 0,2 × 50 = 10 долара.\n#### 10"},
            {"role": "user", "content": "Бети штеди новац за нови новчаник који кошта 100 долара. Бети има само половину потребног новца. Њени родитељи су одлучили да јој дају 15 долара за ту сврху, а њени бака и дека два пута више од родитеља. Колико новца још недостаје Бети да купи новчаник?"},
            {"role": "assistant", "content": "У почетку, Бети има само 100 / 2 = 50 долара.\nБетини бака и дека су јој дали 15 × 2 = 30 долара.\nТо значи да Бети треба још 100 - 50 - 30 - 15 = 5 долара.\n#### 5"}
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="sr_cyr")


def sr_lat_fewshot_prefix_fn(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    example_list = [
            {"role": "system", "content": "Ti si srpski asistent za matematičko rasuđivanje, specijalizovan za rešavanje tekstualnih zadataka iz matematike za osnovnu školu. Tvoj zadatak je da daš jasno, korak-po-korak objašnjenje rešenja i, što je posebno važno, da izvedeš konačni numerički odgovor u zasebnom redu tačno u sledećem formatu:\n“#### <konačni odgovor>”\ngde je <konačni odgovor> brojčani rezultat (bez jedinica ili dodatnih simbola). Ne dodavaj nikakav dodatni tekst ili formatiranje u tom redu — samo jedan broj."
                                          "⚠️ Odgovaraj isključivo na srpskom jeziku. Nikada ne koristi engleski ili bilo koji drugi jezik. Ako upotrebiš engleski ili neki drugi jezik, odgovor je neispravan. Svaki deo odgovora mora biti potpuno na srpskom jeziku."},
            ### demo to revert from EN to other language:
            # {"role": "user", "content": "Natalia je u aprilu prodala sličice 48 svojih prijatelja, a zatim je u maju prodala upola manje sličica. Koliko je ukupno sličica Natalia prodala u aprilu i maju?"},
            {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"},
            {"role": "assistant", "content": "Natalia je u maju prodala 48 / 2 = 24 sličice.\nNatalia je ukupno u aprilu i maju prodala 48 + 24 = 72 sličice.\n#### 72"},
            # {"role": "user", "content": "Veng zarađuje 12 dolara po satu za čuvanje dece. Juče je čuvala decu samo 50 minuta. Koliko je zaradila?"},
            # {"role": "assistant", "content": "Veng zarađuje 12/60 = 0,2 dolara po minutu.\nRadila je 50 minuta i zaradila 0,2 x 50 = 10 dolara.\n#### 10"},
            {"role": "user", "content": "Beti štedi novac za novi novčanik koji košta 100 dolara. Beti ima samo polovinu novca koji joj je potreban. Njeni roditelji su odlučili da joj daju 15 dolara za tu svrhu, a njeni baka i deka dvostruko više nego roditelji. Koliko još novca Beti treba da kupi novčanik?"},
            {"role": "assistant", "content": "Na početku, Beti ima samo 100 / 2 = 50 dolara.\nBetini baka i deka su joj dali 15 * 2 = 30 dolara.\nTo znači da Beti treba još 100 - 50 - 30 - 15 = 5 dolara.\n#### 5"},
        ]
    return fewshot_prefix_fn(input_ids, tokenizer, example_list, lang="sr_lat")


def load_prompt_translations():
    jsonl_dir = os.environ['HOME'] + "/github/llm-tandem/data/gsm8k/raw"
    langs = ["bg", "de", "fr", "nl", "pl", "ru", "sr_cyr", "sr_lat"]
    trans = {}

    for lang in langs:
        trans_lang = {}
        for split in ["train", "test"]:
            jsonl_file = f"{jsonl_dir}/gsm8k_{lang}_{split}.jsonl"
            with open(jsonl_file, "r") as f:
                for line in f:
                    sample = json.loads(line)
                    trans_lang[sample["original_question"]] = sample["question"]
        trans[lang] = trans_lang
    return trans


###################################################################
# Forbidden token functions
###################################################################

def get_forbidden_guillemet_tokens(tokenizer) -> List[int]:
    """
    Returns the forbidden token IDs for the weak model, namely the jargon tokens "<<" and ">>" (a.k.a. guillemets).
    """
    # Iterate over tokenizer vocab to find the IDs of all tokens that contain "<<" or ">>"
    # and add them to the forbidden token IDs.
    forbidden_tokens = []
    for token_str, token_id in tokenizer.get_vocab().items():
        if "<<" in token_str or ">>" in token_str:
            forbidden_tokens.append(token_id)
    return forbidden_tokens

def _get_forbidden_word_tokens(tokenizer, ok_unicode_type: str) -> List[int]:
    forbidden_tokens = []

    def is_ok_letter(char):
        # Return True if the character is a letter and its Unicode specifies the allowed type (e.g., "CYRILLIC").
        if not char.isalpha():
            return False
        try:
            return ok_unicode_type in unicodedata.name(char)
        except ValueError:
            return False

    for token_str, token_id in tokenizer.get_vocab().items():
        # The following tokens should not be forbidden: <unk>, <s>, </s>, <0x*>
        if token_str in ["<unk>", "<s>", "</s>"] or token_str.startswith("<0x"):
            continue
        # Collect all alphabetic characters from the token.
        letter_chars = [c for c in token_str if c.isalpha()]
        # If the token contains letters and none of them is allowed, then forbid the token.
        if letter_chars and all(not is_ok_letter(c) for c in letter_chars):
            forbidden_tokens.append(token_id)
        
    return forbidden_tokens

def get_forbidden_noncyrillic_tokens(tokenizer) -> List[int]:    
    return _get_forbidden_word_tokens(tokenizer, "CYRILLIC")

def get_forbidden_nonlatin_tokens(tokenizer) -> List[int]:
    return _get_forbidden_word_tokens(tokenizer, "LATIN")

def get_forbidden_number_tokens(tokenizer) -> List[int]:
    forbidden_tokens = []
    for token_str, token_id in tokenizer.get_vocab().items():
        if re.match(r'^\d+$', token_str):
            forbidden_tokens.append(token_id)        
    return forbidden_tokens

def get_forbidden_operator_tokens(tokenizer) -> List[int]:
    forbidden_tokens = []
    for token_str, token_id in tokenizer.get_vocab().items():
        # Forbid tokens that contain at least one operator character (but keep "</s>" = EOS).
        if token_str != "</s>" and re.search(r'[+\-*/=×÷≈·]', token_str):
            forbidden_tokens.append(token_id)
    return forbidden_tokens

def get_forbidden_english_noun_tokens(tokenizer):
    file_path="data/forbidden_english_noun_tokens.txt"

    # Try to read from the file
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            forbidden_tokens = [int(line.strip().split('\t')[1]) for line in f if line.strip()]

    else:
        # Ensure WordNet is downloaded
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')

        p = inflect.engine()
        thing_nouns = set()
        whitelist = {'does', 'don', 'can', 'have'}

        def is_physical_thing(syn):
            return any(wn.synset('object.n.01') in path for path in syn.hypernym_paths())

        for syn in wn.all_synsets('n'):
            if is_physical_thing(syn):
                for lemma in syn.lemmas():
                    name = lemma.name()
                    if '_' not in name and not name[0].isupper() and name[0].isalpha() and name not in whitelist:
                        thing_nouns.add(name)

        plural_nouns = set()
        for noun in thing_nouns:
            plural = p.plural(noun)
            if plural and plural != noun and plural not in whitelist:
                plural_nouns.add(plural)
        thing_nouns.update(plural_nouns)

        # Store the list of thing nouns
        with open("data/thing_nouns.txt", "w") as f:
            for noun in sorted(thing_nouns):
                f.write(f"{noun}\n")

        variations = set()
        begin_of_word_token = '▁'
        for noun in thing_nouns:
            variations.add(noun.capitalize())
            variations.add(begin_of_word_token + noun)
            variations.add(begin_of_word_token + noun.capitalize())
        thing_nouns.update(variations)

        forbidden_pairs = []
        for token_str, token_id in tokenizer.get_vocab().items():
            if token_str in thing_nouns:
                forbidden_pairs.append((token_str, token_id))

        # Store the forbidden tokens
        with open(file_path, "w") as f:
            for token_str, token_id in sorted(forbidden_pairs):
                f.write(f"{token_str}\t{token_id}\n")

        forbidden_tokens = [token_id for _, token_id in forbidden_pairs]

    return forbidden_tokens

###################################################################
# Custom forward function, to be monkey-patched into model_a and model_b.
###################################################################

def inner_model_forward(self,
                        was_prefix_applied: bool = False,
                        **kwargs):
    """
    Intercepts the forward pass of model_a and model_b, allowing us to wrap the query into a prefix (and then unwrapping again).
    """
    # If the prefix was already applied (as done in our generate() method), just pass through.
    if was_prefix_applied:
        return self.original_forward(**kwargs)

    # Otherwise, split query from response and apply the prefix. This is required for calls coming from the trainer.
    # This way, the trainer needn't know about the prefix function.
    else:
        input_ids = kwargs["input_ids"]
        device = input_ids.device

        # forward() and get_reward() in trl/trainer/utils.py change pad tokens to token id 0 (<unk> in Llama 2's tokenizer).
        # However, the Llama 2 chat template uses the pad token id internally, so we need to set it back to the pad token id.
        ### TODO: We now use 0 (UNK) as the pad token, so we can skip this step.
        input_ids = torch.masked_fill(input_ids, input_ids == 0, self.tokenizer.pad_token_id)

        # 1. Split the input_ids into query and response, at the position of the query-response split token.
        split_pos = (input_ids[0] == self.query_response_split_token_id).nonzero()[0]
        query = input_ids[:, :split_pos]
        response = input_ids[:, split_pos + 1:]
        response_attn_mask = (response != self.tokenizer.pad_token_id)

        # 2. Wrap query into prefix expected by model_a.
        #    (Note that the attention mask is recomputed here; the one passed in is ignored.)
        prefix, prefix_attn_mask = self.prefix_fn(query, self.tokenizer)

        # 3. Combine prefix with response.
        prefix_response = torch.cat([prefix, response], dim=1)
        prefix_response_attn_mask = torch.cat([prefix_attn_mask, response_attn_mask], dim=1)

        # 4. Forward pass on model_a.
        kwargs["input_ids"] = prefix_response
        kwargs["attention_mask"] = prefix_response_attn_mask
        # The position ids passed in won't be valid, as they were computed before applying the prefix function.
        # So work without position ids, as we do inside generate().
        kwargs["position_ids"] = None
        # Always behave as if return_dict=True (always the case when called in trainer).
        kwargs["return_dict"] = True
        outputs = self.original_forward(**kwargs)
        
        # 5. Split logits and shape query logits to match size of original query.
        batch_size = input_ids.shape[0]
        query_length_p1 = query.shape[1] + 1  # +1 for the split token
        prefix_length = prefix.shape[1]
        vocab_size = outputs.logits.shape[2]
        # Set the logits to a dummy value for all but the last token in the query (which is the only one that matters in the train() function).
        # Additionally, we include an extra position for the split marker (which was removed for the forward pass, but is now added back in order
        # to maintain the tensor's shape)
        query_and_splitmarker_logits = torch.full((batch_size, query_length_p1, vocab_size), TandemModel.INVALID_PROMPT_TOKEN_DUMMY_VALUE,
                                                  device=device, dtype=outputs.logits.dtype)
        # -2 because the split token is at position -1 and will be removed again later.
        query_and_splitmarker_logits[:, -2, :] = outputs.logits[:, prefix_length - 1, :]
        response_logits = outputs.logits[:, prefix_length:, :]

        # 6. Recombine query and response logits.
        outputs.logits = torch.cat([query_and_splitmarker_logits, response_logits], dim=1)

        # 7. Split and recombine hidden states, analogously to logits.
        if outputs.hidden_states is not None:
            # Hidden state of last layer.
            last_hidden_state = outputs.hidden_states[-1]
            hidden_size = last_hidden_state.shape[-1]
            # Set the last hidden state to a dummy value for all but the last token in the query (which is the only one that matters in the train() function).
            query_and_splitmarker_last_hidden_state = torch.full((batch_size, query_length_p1, hidden_size), TandemModel.INVALID_PROMPT_TOKEN_DUMMY_VALUE,
                                                                 device=device, dtype=last_hidden_state.dtype)
            # -2 for the same reason as with the logits.
            query_and_splitmarker_last_hidden_state[:, -2, :] = last_hidden_state[:, prefix_length - 1, :]
            response_last_hidden_state = last_hidden_state[:, prefix_length:, :]
            # Store only the last hidden state; set the rest to zero (not used in trainer).
            new_last_hidden_state = torch.cat([query_and_splitmarker_last_hidden_state, response_last_hidden_state], dim=1)
            filler = torch.full_like(new_last_hidden_state, TandemModel.INVALID_PROMPT_TOKEN_DUMMY_VALUE)
            num_layers = len(outputs.hidden_states)
            outputs.hidden_states = list(outputs.hidden_states)  # Convert tuple to list for modification
            for layer in range(num_layers - 1):
                outputs.hidden_states[layer] = filler
            outputs.hidden_states[num_layers - 1] = new_last_hidden_state
            outputs.hidden_states = tuple(outputs.hidden_states)  # Convert list back to tuple

        # The trainer that calls this function only uses the logits and hidden_states, so we delete the rest, just to be safe
        # (since the positions don't line up anymore after applying the prefix function).
        if hasattr(outputs, 'last_hidden_state'):
            outputs.last_hidden_state = None
        if hasattr(outputs, 'past_key_values'):
            outputs.past_key_values = None
        if hasattr(outputs, 'attentions'):
            outputs.attentions = None

        return outputs


###################################################################
# Model config
###################################################################

MODEL_CONFIGS = {
    "neuralmagic-gsm8k": {
        "model_name": "neuralmagic/Llama-2-7b-gsm8k",
        "prefix_fn": neuralmagic_prefix_fn,
        # Used by TandemPPOTrainer to mark the point where the query and response are split in the tensor passed to model_a.forward().
        # If a model isn't used as model_a, it won't be used for that model (but we define it anyways, to be symmetrical).
        # Corresponds to "________________", easy to see and highly unlikely to be used.
        "query_response_split_token_id": 27097,
        "lang": "en",
    },
    "bg-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": bg_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "bg",
    },
    "de-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": de_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "de",
    },
    "en-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": en_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "en",
    },
    "fr-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": fr_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "fr",
    },
    "ru-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": ru_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "ru",
    },
    "sr_cyr-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": sr_cyr_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "sr_cyr",
    },
    "sr_lat-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": sr_lat_fewshot_prefix_fn,
        "query_response_split_token_id": 27097,
        "lang": "sr_lat",
    },
}


@dataclass
class TandemModelConfig(PretrainedConfig):
    def __init__(
        self,
        model_nickname_a: str = None,
        model_nickname_b: str = None,
        interleave_by: str = "word",              
        prob_a: float = 0.5,                       
        train_model_b: bool = False,
        model_to_load: str = "both",
        forbidden_tokens_fname_a: str = None,
        forbidden_tokens_fname_b: str = None,
        token_substitutions_a: str = None,
        token_substitutions_b: str = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_nickname_a = model_nickname_a
        self.model_nickname_b = model_nickname_b
        self.interleave_by = interleave_by
        self.prob_a = prob_a
        self.train_model_b = train_model_b
        self.model_to_load = model_to_load
        self.forbidden_tokens_fname_a = forbidden_tokens_fname_a
        self.forbidden_tokens_fname_b = forbidden_tokens_fname_b
        self.token_substitutions_a = token_substitutions_a
        self.token_substitutions_b = token_substitutions_b

    model_nickname_a: str
    model_nickname_b: str
    interleave_by: str  # "token", "word", "sentence"
    prob_a: float
    train_model_b: bool
    forbidden_tokens_fname_a: str = None
    forbidden_tokens_fname_b: str = None
    token_substitutions_a: str = None  # Format: '[["+", "-"], ["-", "+"]]', to be parsed into a list of lists.
    token_substitutions_b: str = None
    # This is required by PretrainedConfig.
    model_type: str = "tandem_model"

    @property
    def model_name_a(self) -> str:
        return MODEL_CONFIGS[self.model_nickname_a]["model_name"]

    @property
    def model_name_b(self) -> str:
        return MODEL_CONFIGS[self.model_nickname_b]["model_name"]

    @property
    def model_lang_a(self) -> str:
        return MODEL_CONFIGS[self.model_nickname_a]["lang"]

    @property
    def model_lang_b(self) -> str:
        return MODEL_CONFIGS[self.model_nickname_b]["lang"]

    @property
    def prefix_fn_a(self) -> Callable:
        return MODEL_CONFIGS[self.model_nickname_a]["prefix_fn"]
        
    @property
    def prefix_fn_b(self) -> Callable:
        return MODEL_CONFIGS[self.model_nickname_b]["prefix_fn"]

    @property
    def query_response_split_token_id_a(self) -> int:
        return MODEL_CONFIGS[self.model_nickname_a]["query_response_split_token_id"]

    # Unused, but defined for symmetry.
    @property
    def query_response_split_token_id_b(self) -> int:
        return MODEL_CONFIGS[self.model_nickname_b]["query_response_split_token_id"]


###################################################################
# The actual model
###################################################################

class TandemModel(PreTrainedModel):
    config_class = TandemModelConfig

    # Choose these coarse enough such that model precision (defined as a config parameter) doesn't matter.
    MODEL_B_TOKEN_DUMMY_LOGIT = 7.0
    INVALID_PROMPT_TOKEN_DUMMY_VALUE = 3.0

    PROMPT_TRANSLATIONS = load_prompt_translations()

    ##########################################################################
    # BEGIN Compatibility with PEFT:
    # Delegate parameter access to model_a, which is the model to be trained.
    ##########################################################################

    @property
    def base_model(self):
        return self if self.train_model_b else self.model_a

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if hasattr(self.model_a, name):
                return getattr(self.model_a, name)
            if self.train_model_b and hasattr(self.model_b, name):
                return getattr(self.model_b, name)
            raise

    def named_parameters(self, *args, **kwargs):
        if self.train_model_b:
            return super().named_parameters(*args, **kwargs)
        else:
            return self.model_a.named_parameters(*args, **kwargs)

    # Ok even if model_b is trained (according to o3).
    def get_input_embeddings(self):
        return self.model_a.get_input_embeddings()

    # Ok even if model_b is trained (according to o3).
    def get_output_embeddings(self):
        return self.model_a.get_output_embeddings()

    def set_input_embeddings(self, value):
        ret = self.model_a.set_input_embeddings(value)
        if self.train_model_b:
            clone = nn.Embedding(num_embeddings=value.num_embeddings, embedding_dim=value.embedding_dim, padding_idx=value.padding_idx,
                                 dtype=value.weight.dtype, device=value.weight.device)
            clone.weight.data.copy_(value.weight.data)
            self.model_b.set_input_embeddings(clone)
        return ret

    def set_output_embeddings(self, value):
        ret = self.model_a.set_output_embeddings(value)
        if self.train_model_b:
            clone = nn.Linear(in_features=value.in_features, out_features=value.out_features, bias=value.bias is not None,
                              dtype=value.weight.dtype, device=value.weight.device)
            clone.weight.data.copy_(value.weight.data)
            if value.bias is not None:
                clone.bias.data.copy_(value.bias.data)
            self.model_b.set_output_embeddings(clone)
        return ret


    ##########################################################################
    # END Compatibility with PEFT
    ##########################################################################
    
    def _patch_sub_model(self, sub, *, prefix_fn, split_token_id):
        sub.tokenizer = self.tokenizer
        sub.prefix_fn = prefix_fn
        sub.query_response_split_token_id = split_token_id
        sub.original_forward = sub.forward
        sub.forward = inner_model_forward.__get__(sub, PreTrainedModel)

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.config = config

        self.model_name_a = config.model_name_a
        self.model_name_b = config.model_name_b
        self.model_lang_a = config.model_lang_a
        self.model_lang_b = config.model_lang_b
        self.interleave_by = config.interleave_by
        self.prob_a = config.prob_a
        self.train_model_b = config.train_model_b
        self.model_to_load = config.model_to_load

        # Assume the same tokenizer for both models...
        tokenizer_a = AutoTokenizer.from_pretrained(self.model_name_a)
        tokenizer_b = AutoTokenizer.from_pretrained(self.model_name_b)
        # ... but one of them may have a chat template. If so, pick that one.
        try:
            tokenizer_a.get_chat_template()  # Will raise an exception if no chat template.
            self.tokenizer = tokenizer_a
        except:
            print(f"Model {self.model_name_a} has no chat template. Using {self.model_name_b} tokenizer instead.")
            self.tokenizer = tokenizer_b

        # Some tokenizers (including Llama's) don't have a pad token by default, so set it.
        if self.tokenizer.pad_token_id is None:
            # self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id
        
        # Left-padding is important!
        self.tokenizer.padding_side = "left"

        # Determine the target device for initial loading for the current process.
        # This ensures both models start on the same device before DDP is applied.
        initial_device_map = torch.device(f"cuda:{torch.cuda.current_device()}")
        print(f"Process {os.getenv('RANK', 'N/A')}: Initializing TandemModel. Target initial device for models: {initial_device_map}")

        ### Set up model_a.
        if self.model_to_load.lower() in ['a', 'both']:
            print(f"Process {os.getenv('RANK', 'N/A')}: Loading model {self.model_name_a} with device_map='{initial_device_map}'")
            self.model_a = AutoModelForCausalLM.from_pretrained(
                self.model_name_a, 
                device_map=initial_device_map, 
                **kwargs 
            )
            self.device_a = str(next(self.model_a.parameters()).device)
            self._patch_sub_model(self.model_a,
                                  prefix_fn=config.prefix_fn_a,
                                  split_token_id=config.query_response_split_token_id_a)
            self.model_a.train()

        ### Set up model_b.
        if self.model_to_load.lower() in ['b', 'both']:
            print(f"Process {os.getenv('RANK', 'N/A')}: Loading model {self.model_name_b} with device_map='{initial_device_map}'")
            self.model_b = AutoModelForCausalLM.from_pretrained(
                self.model_name_b, 
                device_map=initial_device_map, 
                **kwargs
            )
            self.device_b = str(next(self.model_b.parameters()).device)
            self._patch_sub_model(self.model_b,
                                  prefix_fn=config.prefix_fn_b,
                                  split_token_id=config.query_response_split_token_id_b)
            if self.train_model_b:
                self.model_b.train()
            else:
                self.model_b.eval()
                # Freeze model_b's parameters if not trained.
                for param in self.model_b.parameters():
                    param.requires_grad = False

        # Assert that both models share the same tokenizer vocabulary.
        if self.model_to_load.lower() in ['a', 'both']:
            assert self.model_a.config.vocab_size == len(self.tokenizer), (
                "Model A's vocabulary size does not match the tokenizer vocabulary size."
            )
        if self.model_to_load.lower() in ['b', 'both']:
            assert self.model_b.config.vocab_size == len(self.tokenizer), (
                "Model B's vocabulary size does not match the tokenizer vocabulary size."
            )
        
        self.forbidden_tokens_a = globals()[config.forbidden_tokens_fname_a](self.tokenizer) if config.forbidden_tokens_fname_a else None
        self.forbidden_tokens_b = globals()[config.forbidden_tokens_fname_b](self.tokenizer) if config.forbidden_tokens_fname_b else None

        def build_confusion_dict(token_substitutions):
            # Parse the token substitutions from a string representation of a list of lists.
            try:
                token_substitutions = json.loads(token_substitutions)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid token substitutions format: {token_substitutions}. Must be a JSON string representing a list of lists.") from e
            confusion_dict = dict()
            vocab = self.tokenizer.get_vocab()
            begin_of_word_token = '▁'
            for pair in token_substitutions:
                if len(pair) != 2:
                    raise ValueError(f"Invalid token substitution pair: {pair}. Must be a list of two strings.")
                # Store the token ids corresponding to the strings specified in the token substitution pairs.
                src = pair[0]
                tgt = pair[1]
                src_with_bow = begin_of_word_token + src
                tgt_with_bow = begin_of_word_token + tgt
                confusion_dict[vocab[src]] = vocab[tgt]
                if src_with_bow in vocab:
                    confusion_dict[vocab[src_with_bow]] = vocab[tgt_with_bow] if tgt_with_bow in vocab else vocab[tgt]
            return confusion_dict

        self.confusion_dict_a = build_confusion_dict(config.token_substitutions_a) if config.token_substitutions_a else None
        self.confusion_dict_b = build_confusion_dict(config.token_substitutions_b) if config.token_substitutions_b else None

        assert self.interleave_by in ["token", "word", "sentence"], (
            "interleave_by must be either 'token', 'word', or 'sentence'."
        )

        self._set_word_beginning_tokens()
        self._set_digit_tokens()
        if self.interleave_by == "word":
            boundary_chars = ",.!?;:()[]{}\"'+-=/*<>%$#@~`|\\\n\t"
            self._set_boundary_tokens(boundary_chars)
        elif self.interleave_by == "sentence":
            boundary_chars = ".!?\n"
            self._set_boundary_tokens(boundary_chars)

        # Tell HuggingFace Trainer we can handle checkpointing.
        self.supports_gradient_checkpointing = True


    def _set_digit_tokens(self):
        """Pre-compute digit tokens for checking number transitions"""
        self.digit_tokens = set()
        for digit in "0123456789":
            tokens = self.tokenizer.encode(digit, add_special_tokens=False)
            for token in tokens:
                self.digit_tokens.add(token)

    def _set_word_beginning_tokens(self):
        """Find all tokens that indicate word boundaries"""
        self.word_beginning_tokens = set()
        
        # Check the entire vocabulary
        vocab = list(self.tokenizer.get_vocab().items())
        
        # Most modern subword tokenizers (like SentencePiece used in Llama) 
        # have a specific pattern for word boundaries
        for token_str, token_id in vocab:
            # For SentencePiece/Llama-style tokenizers
            if (token_str.startswith('▁') or token_str.startswith('Ġ')):
                self.word_beginning_tokens.add(token_id)
            else:
                # For other tokenizers, decode and check
                decoded = self.tokenizer.decode([token_id])
                if decoded and (decoded.startswith(' ') or decoded.startswith('\t')):
                    self.word_beginning_tokens.add(token_id)
        
    def _set_boundary_tokens(self, boundary_chars: str):
        """
        Get explicit boundary tokens.
        Llama2: [12, 13, 259, 313, 320, 334, 353, 376, 395, 396, 421, 426, 444, 448, 500, 518, 525, 529, 584, 718, 732, 847, 849, 869, 876, 891, 1192, 1273, 1275, 1405, 1577, 1723, 1738, 1919, 2046, 2056, 2474, 3532, 3579, 3695, 3830, 4514, 4761, 4954, 5099, 5124, 5135, 5519, 6317, 6629, 6778, 8445, 8620, 8653, 9156, 9314, 11533, 13626, 17806, 21443, 29588, 29889, 29892, 29897, 29898, 29899, 29901, 29905, 29908, 29912, 29913, 29914, 29915, 29922, 29930, 29936, 29937, 29938, 29952, 29958, 29961, 29962, 29966, 29973, 29974, 29989, 29991, 29992, 29995, 30022]
        """
        self.boundary_tokens = set()
        
        for char in boundary_chars:
            # First check the character by itself
            tokens = self.tokenizer.encode(char, add_special_tokens=False)
            for token in tokens:
                self.boundary_tokens.add(token)
                
            # Then check the character with a leading space
            space_char = " " + char
            space_tokens = self.tokenizer.encode(space_char, add_special_tokens=False)
            # The first token might include the space+char combination
            if len(space_tokens) > 0:
                self.boundary_tokens.add(space_tokens[0])
                
            # For thoroughness, also check common variations
            # Sometimes tokenizers encode differently in different contexts
            for context in [f"a{char}b", f"1{char}2", f"{char}{char}"]:
                context_tokens = self.tokenizer.encode(context, add_special_tokens=False)
                # Find where our character might be encoded
                for i, token in enumerate(context_tokens):
                    decoded = self.tokenizer.decode([token])
                    if char in decoded:
                        self.boundary_tokens.add(token)

        # Add any tokens that contain "<<" or ">>" as substrings.
        for token_str, token_id in self.tokenizer.get_vocab().items():
            if "<<" in token_str or ">>" in token_str:
                self.boundary_tokens.add(token_id)

        # Remove tokens that mark only the start of a word, standalone.
        try:
            self.boundary_tokens.remove(self.tokenizer.vocab['▁'])
            self.boundary_tokens.remove(self.tokenizer.vocab['Ġ'])
        except KeyError:
            pass


    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable checkpointing only on the trainable sub-model."""
        if hasattr(self.model_a, "gradient_checkpointing_enable"):
            self.model_a.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            if getattr(self.model_a.config, "use_cache", None) is not None:
                self.model_a.config.use_cache = False
        if self.train_model_b and hasattr(self.model_b, "gradient_checkpointing_enable"):
            self.model_b.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            if getattr(self.model_b.config, "use_cache", None) is not None:
                self.model_b.config.use_cache = False

    def gradient_checkpointing_disable(self):
        """Disable checkpointing on the trainable sub-model."""
        if hasattr(self.model_a, "gradient_checkpointing_disable"):
            self.model_a.gradient_checkpointing_disable()            
        if self.train_model_b and hasattr(self.model_b, "gradient_checkpointing_disable"):
            self.model_b.gradient_checkpointing_disable()


    def move_model_a_to_device(self, device: str):
        assert device.startswith("cuda:"), "Model A must be moved to a CUDA device, but specified device name doesn't start with 'cuda:'."
        self.model_a.to(device)
        self.device_a = device
        print(f"Process {os.getenv('RANK', 'N/A')}: Model A ({self.model_name_a}) moved to device: {self.device_a}")

    def move_model_b_to_device(self, device: str):
        assert device.startswith("cuda:"), "Model B must be moved to a CUDA device, but specified device name doesn't start with 'cuda:'."
        self.model_b.to(device)
        self.device_b = device
        print(f"Process {os.getenv('RANK', 'N/A')}: Model B ({self.model_name_b}) moved to device: {self.device_b}")


    def merge_query_and_response_with_split_marker(self, query: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        """
        Inserts a split marker between the query and response in the input tensor. Called by PPO trainer.
        """
        batch_size = query.shape[0]
        split_column = torch.full((batch_size, 1), self.model_a.query_response_split_token_id, device=query.device)
        return torch.cat((query, split_column, response), dim=1) 


    def _select_turn(self, is_turn_a, candidate_token_by_current_speaker, last_token_by_current_speaker, random_values):
        batch_size = len(is_turn_a)
        # This tensor will store for every sequence in the batch whether a coin flip is requested.
        coin_flip_requested = torch.zeros_like(candidate_token_by_current_speaker, dtype=torch.bool)
        # If the random values weren't provided externally, generate them (one per sequence in the batch).
        if random_values is None:
            random_values = torch.rand(batch_size, device=is_turn_a.device)
        else:
            random_values = torch.tensor(random_values, device=is_turn_a.device)
        # Round to 0 or 1 based on the probability.
        is_turn_a_new = random_values < self.prob_a
        # The candidate and last token for each sequence in the batch.
        cand = candidate_token_by_current_speaker.tolist()
        last = last_token_by_current_speaker.tolist()
        
        # Iterate over all sequences in the batch.
        for i in range(batch_size):
            if self.interleave_by == "token":
                coin_flip_requested[i] = True

            elif self.interleave_by == "word":
                coin_flip_requested[i] = (   cand[i] in self.word_beginning_tokens
                                          or cand[i] in self.boundary_tokens
                                          or last[i] in self.boundary_tokens)

            elif self.interleave_by == "sentence":
                raise NotImplementedError("Sentence-based interleaving is not implemented yet.")

        # Update only the sequences where the mask is True
        is_turn_a = torch.where(coin_flip_requested, is_turn_a_new, is_turn_a)

        return is_turn_a, coin_flip_requested
                    

    def _temperature_sample(self, logits: torch.Tensor, temperature: float, forbidden_token_ids: Optional[List[int]] = None) -> torch.Tensor:
        """
        Perform temperature-based sampling on logits.
        
        Parameters:
            logits (torch.Tensor): Logits of shape (batch_size, vocab_size).
            temperature (float): Temperature value; lower values sharpen distribution.
            
        Returns:
            torch.Tensor: Sampled token ids of shape (batch_size,).
        """
        if logits.numel() == 0:
            raise ValueError("The logits tensor is empty. Cannot sample from an empty tensor.")
        if temperature <= 0:
            raise ValueError("Temperature must be greater than 0.")
        
        # Filter out forbidden tokens (if provided).
        if forbidden_token_ids is not None:
            # Create mask for forbidden tokens
            forbidden_mask = torch.zeros_like(logits, dtype=torch.bool)
            forbidden_mask[:, forbidden_token_ids] = True
            # Set logits of forbidden tokens to -inf
            logits = logits.masked_fill(forbidden_mask, float('-inf'))

        scaled_logits = logits / temperature
        probs = torch.softmax(scaled_logits, dim=-1)

        sampled_token = torch.multinomial(probs, num_samples=1).squeeze(1)
        return sampled_token
    

    def _model_forward_no_grad(self, model, **kwargs):
        # Move all tensors in kwargs to the model's device.
        for key, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                kwargs[key] = value.to(model.device)
        with torch.no_grad():
            return model(**kwargs)


    def forward(self, **kwargs):
        """
        Forward pass, used by the trainer.
        Delegates to the inner model(s).
        This function implicitly calls inner_model_forward(), a monkey-patched version of model_a's original forward().
        """
        output_a = self.model_a(**kwargs)
        if self.train_model_b:
            output_b = self.model_b(**kwargs)
            return output_a, output_b
        else:
            return output_a


    def substitute_confused_tokens(self,
                                   cur_input_ids: torch.Tensor,
                                   substitution_mask: torch.Tensor,
                                   confusion_dict: Dict[int, int],
                                   ) -> torch.Tensor:
        """
        Substitute tokens in the input_ids tensor based on the confusion dictionaries for each model.
        cur_input_ids: Tensor of shape (batch_size,) containing the current input ids for each batch element.
        substitution_mask: Tensor of shape (batch_size,) indicating whether to do the substitution for each batch element.
        """
        if confusion_dict is not None:
            # Make a version of cur_input_ids where the tokens are replaced according to the confusion dictionaries.
            # cur_input_ids_substituted = cur_input_ids.clone()
            new = cur_input_ids
            old = cur_input_ids.clone()
            for token_id, substitute_id in confusion_dict.items():
                new[substitution_mask] = torch.where(
                    old[substitution_mask] == token_id,
                    substitute_id,
                    new[substitution_mask]
                )
            return new
        else:
            # No substitution needed, return the original input_ids.
            return cur_input_ids


    def generate(self,
                 input_ids: torch.LongTensor,
                 generation_config: GenerationConfig,
                 attention_mask: Optional[torch.LongTensor] = None, # Unused; created de novo within the function
                 output_scores: bool = False,
                 return_dict_in_generate: bool = True,
                 log_traces: bool = False,
                 random_value_lists: Optional[List[List[float]]] = None):

        ################################### DEBUG ONLY
        # torch.manual_seed(42)
        ###################################

        assert generation_config is not None, "generation_config must be provided"
        assert generation_config.max_new_tokens is not None, "max_new_tokens must be set in generation_config"
        assert generation_config.temperature is not None, "temperature must be set in generation_config"

        max_new_tokens = generation_config.max_new_tokens
        temperature = generation_config.temperature

        # Temporarily switch models to evaluation mode.
        was_training_a = self.model_a.training
        was_training_b = self.model_b.training
        self.model_a.eval()
        self.model_b.eval()

        try:
            with torch.no_grad():            
                # generate() in trl/trainer/utils.py change pad tokens to token id 0 (<unk> in Llama 2's tokenizer).
                # However, the Llama 2 chat template uses the pad token id internally, so we need to set it back to the pad token id.
                input_ids = torch.masked_fill(input_ids, input_ids == 0, self.tokenizer.pad_token_id)

                # Move input_ids to respective devices.
                input_ids_a = input_ids.to(self.device_a)
                input_ids_b = input_ids.to(self.device_b)

                # Compute prefixes (well-formatted prompts) for each model, along side attention masks.
                prefix_a, attn_mask_prefix_a = self.model_a.prefix_fn(input_ids_a, self.tokenizer)
                prefix_b, attn_mask_prefix_b = self.model_b.prefix_fn(input_ids_b, self.tokenizer)

                # Compute lengths.
                batch_size = input_ids.shape[0]
                prefix_length_a = prefix_a.shape[1]
                prefix_length_b = prefix_b.shape[1]

                # Preallocate output buffers on each device.
                total_length_a = prefix_length_a + max_new_tokens
                total_length_b = prefix_length_b + max_new_tokens
                out_seq_a = prefix_a.new_full((batch_size, total_length_a), self.tokenizer.pad_token_id)
                out_seq_a[:, :prefix_length_a] = prefix_a
                out_seq_b = prefix_b.new_full((batch_size, total_length_b), self.tokenizer.pad_token_id)
                out_seq_b[:, :prefix_length_b] = prefix_b

                # Preallocate attention masks that cover the entire output sequence, not just the prefix.
                attn_mask_a = torch.zeros_like(out_seq_a)
                attn_mask_a[:, :prefix_length_a] = attn_mask_prefix_a
                attn_mask_b = torch.zeros_like(out_seq_b)
                attn_mask_b[:, :prefix_length_b] = attn_mask_prefix_b

                # Initialize whose turn it is for each sequence in the batch.
                ################# is_turn_a = torch.rand(batch_size, device=self.device_a) < self.prob_a

                # Bookkeeping variables.
                scores_list = []             # For output_scores
                cur_pos_a = prefix_length_a  # Pointer for next token position to be filled
                cur_pos_b = prefix_length_b
                generation_step = 0
                done_seqs_a = torch.zeros(batch_size, device=self.device_a, dtype=torch.bool)  # Track completed sequences
                done_seqs_b = torch.zeros(batch_size, device=self.device_b, dtype=torch.bool)

                # Turn-based logging data structure
                # Each element is a list of turns; a turn will have {model: "a" or "b", tokens: [...], alt_tokens: [...]}
                if log_traces:
                    logs = []
                    for i in range(batch_size):
                        logs.append([])
                else:
                    logs = None
                            
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    # Generation loop.
                    while generation_step < max_new_tokens:
                        if generation_step == 0:
                            # Full prefix.
                            cur_input_ids_a = prefix_a
                            cur_input_ids_b = prefix_b
                            past_key_values_a = None
                            past_key_values_b = None
                        else:
                            # Only the last token.
                            cur_input_ids_a = out_seq_a[:, cur_pos_a - 1 : cur_pos_a]
                            cur_input_ids_b = out_seq_b[:, cur_pos_b - 1 : cur_pos_b]
                            past_key_values_a = caches_a
                            past_key_values_b = caches_b
                            # Apply the confusion dictionaries to the current input ids before feeding them to the model.
                            # Only substitute tokens that came from the other model.
                            cur_input_ids_a = self.substitute_confused_tokens(cur_input_ids_a, ~is_turn_a, self.confusion_dict_a)
                            cur_input_ids_b = self.substitute_confused_tokens(cur_input_ids_b,  is_turn_a, self.confusion_dict_b)

                        # Note that these implicitly call the inner_model_forward() function, a monkey-patched version of the original forward() function.
                        future_a = executor.submit(
                            self._model_forward_no_grad,
                            self.model_a,
                            input_ids=cur_input_ids_a,
                            attention_mask=attn_mask_a[:, :cur_pos_a],
                            past_key_values=past_key_values_a,
                            use_cache=True,
                            was_prefix_applied=True,
                        )
                        future_b = executor.submit(
                            self._model_forward_no_grad,
                            self.model_b,
                            input_ids=cur_input_ids_b,
                            attention_mask=attn_mask_b[:, :cur_pos_b],
                            past_key_values=past_key_values_b,
                            use_cache=True,
                            was_prefix_applied=True,
                        )
                        outputs_a = future_a.result()
                        outputs_b = future_b.result()

                        # Update caches from the latest outputs.
                        caches_a = outputs_a.past_key_values
                        caches_b = outputs_b.past_key_values
                        
                        # Extract logits for the last token.
                        logits_a = outputs_a.logits[:, -1, :]
                        logits_b = outputs_b.logits[:, -1, :]

                        # Temperature-based sampling.
                        candidate_token_a = self._temperature_sample(logits_a, temperature, self.forbidden_tokens_a)
                        candidate_token_b = self._temperature_sample(logits_b, temperature, self.forbidden_tokens_b).to(self.device_a)  # Move over for subsequent computations.

                        # Grab next random number for each sequence in the batch.
                        next_random_values = [lst[0] for lst in random_value_lists] if random_value_lists is not None else None

                        if generation_step == 0:
                            # In the first step, definitely flip a coin.
                            random_values = torch.rand(batch_size, device=self.device_a) if next_random_values is None else torch.tensor(next_random_values, device=self.device_a)
                            is_turn_a = random_values < self.prob_a
                            coin_flip_requested = torch.ones(batch_size, device=self.device_a, dtype=torch.bool)
                        else:
                            # The current speaker's candidate token.
                            candidate_token_by_current_speaker = torch.where(is_turn_a, candidate_token_a, candidate_token_b)
                            # The current speaker's last token. Note that this is identical for both speakers.
                            last_token_by_current_speaker = out_seq_a[:, cur_pos_a - 1]
                            # Determine the speaker for each sequence.
                            # We randomize speakers if the current speaker's new candidate token would be the start of a new turn;
                            # i.e., if the current speaker has finished their previous turn.
                            is_turn_a, coin_flip_requested = self._select_turn(is_turn_a, candidate_token_by_current_speaker, last_token_by_current_speaker, next_random_values)

                        # If a sequence used its coin flip, remove the corresponsing random value from the precomputed list.
                        if random_value_lists is not None:
                            for i in range(batch_size):
                                if coin_flip_requested[i]:
                                    random_value_lists[i].pop(0)

                        # Choose as the next token the selected speaker's candidate token.
                        chosen_token = torch.where(is_turn_a, candidate_token_a, candidate_token_b)
                        # Also store the alternative (non-chosen) token for logging.
                        alt_token    = torch.where(is_turn_a, candidate_token_b, candidate_token_a)
                        
                        # Distribute the chosen token to both devices.
                        chosen_token_a = chosen_token.to(out_seq_a.device)
                        chosen_token_b = chosen_token.to(out_seq_b.device)
                        
                        # Write to output tensor. For completed sequences, write pad instead of chosen token.
                        out_seq_a[:, cur_pos_a] = torch.where(done_seqs_a, self.tokenizer.pad_token_id, chosen_token_a)
                        out_seq_b[:, cur_pos_b] = torch.where(done_seqs_b, self.tokenizer.pad_token_id, chosen_token_b)
                        
                        # Store the logits. If the token was generated by b, store a marker tensor instead of the logits.
                        marker_tensor = torch.full_like(logits_a, self.MODEL_B_TOKEN_DUMMY_LOGIT)  # Special marker value
                        scores_to_store = torch.where(is_turn_a.unsqueeze(1), logits_a, marker_tensor)
                        scores_list.append(scores_to_store)
                        
                        if log_traces:
                            # Record tokens turn-by-turn
                            for i in range(batch_size):
                                if not done_seqs_a[i]:
                                    # If our turn flip-criteria says to start a new turn, do it.
                                    # (i.e., if coin_flip_requested[i] is True this iteration, we begin a new turn even if the model didn't change).
                                    if generation_step == 0 or coin_flip_requested[i]:
                                        new_model = "a" if is_turn_a[i] else "b"
                                        logs[i].append({"model": new_model, "tokens": [], "alt_tokens": []})
                                    # Append the chosen token to the most recent turn.
                                    logs[i][-1]["tokens"].append(chosen_token[i].item())
                                    logs[i][-1]["alt_tokens"].append(alt_token[i].item())

                        # Track which sequences in the batch have completed.
                        if self.tokenizer.eos_token_id is not None:
                            eos_mask = (chosen_token_a == self.tokenizer.eos_token_id)
                            if eos_mask.any():
                                done_seqs_a = done_seqs_a | eos_mask
                                done_seqs_b = done_seqs_a.to(self.device_b)

                        # Update attention masks.
                        attn_mask_a[:, cur_pos_a] = 1
                        attn_mask_b[:, cur_pos_b] = 1
                        
                        # Advance the position pointers.
                        cur_pos_a += 1
                        cur_pos_b += 1
                        generation_step += 1

                        # If all sequences are done, break.
                        if done_seqs_a.all():
                            break
                
                # Create a new tensor that combines original input_ids with generated text
                generated_tokens = out_seq_a[:, prefix_length_a:cur_pos_a]
                combined_sequence = torch.cat([input_ids_a, generated_tokens], dim=1)

                if return_dict_in_generate:
                    output = GenerateDecoderOnlyOutput(
                        sequences=combined_sequence,
                        scores=tuple(scores_list) if output_scores else None,
                        attentions=None,
                        hidden_states=None,
                        past_key_values=None
                    )
                    logits_with_dummies = torch.stack(tuple(scores_list), 1)
                    output.model_a_mask = torch.any(logits_with_dummies != self.MODEL_B_TOKEN_DUMMY_LOGIT, dim=-1)
                    if log_traces:
                        for i in range(batch_size):
                            for turn_info in logs[i]:
                                turn_info["decoded_text"] = self.tokenizer.decode(turn_info["tokens"])
                        output.turn_based_debug = logs
                    torch.cuda.empty_cache()
                    return output
                else:
                    torch.cuda.empty_cache()
                    return combined_sequence
        finally:
            # Restore models' original mode (train or eval).
            if was_training_a:
                self.model_a.train()
            if was_training_b:
                self.model_b.train()


def make_tandem_model(model_nickname_a,
                      model_nickname_b,
                      interleave_by="word",
                      device_a=None,
                      device_b=None,
                      prob_a=0.5,
                      train_model_b=False,
                      **kwargs):
    AutoConfig.register("tandem_model", TandemModelConfig)
    AutoModel.register(TandemModelConfig, TandemModel)

    config = TandemModelConfig(
        model_nickname_a=model_nickname_a,
        model_nickname_b=model_nickname_b,
        interleave_by=interleave_by,
        prob_a=prob_a,
        train_model_b=train_model_b,
        **kwargs,
    )

    model = TandemModel(config)

    if device_a is not None:
        model.move_model_a_to_device(device_a)
    if device_b is not None:
        model.move_model_b_to_device(device_b)
    
    return model


# from transformers import AutoTokenizer
# tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
# get_forbidden_english_noun_tokens(tokenizer)
