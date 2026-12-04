import streamlit as st
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from translate import Translator

# Baixa os recursos do NLTK (léxico do VADER, tokenizador e etiquetador gramatical)
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

# Cria o analisador de sentimentos e o tradutor (português -> inglês)
analisador = SentimentIntensityAnalyzer()
tradutor = Translator(from_lang="pt", to_lang="en")

# Descrição das tags de verbos do padrão Penn Treebank
tags_verbos = {
    "VB": "Verbo na forma base/infinitivo",
    "VBD": "Verbo no passado",
    "VBG": "Verbo no gerúndio ou particípio presente",
    "VBN": "Verbo no particípio passado",
    "VBP": "Verbo no presente, exceto 3ª pessoa do singular",
    "VBZ": "Verbo no presente, 3ª pessoa do singular",
    "MD": "Verbo modal",
}

# Título e entrada de texto (em português)
st.title("Análise de Sentimentos")
texto = st.text_area("Digite um texto em português:")

# Ao clicar no botão, faz a análise
if st.button("Analisar"):
    if texto.strip() == "":
        st.warning("Digite um texto primeiro.")
    else:
        # O VADER entende inglês, então traduzimos antes de analisar
        texto_en = tradutor.translate(texto)

        # Calcula a pontuação compound (de -1 a +1)
        score = analisador.polarity_scores(texto_en)["compound"]

        # Define o rótulo pelo score
        if score >= 0.05:
            label = "Positivo"
        elif score <= -0.05:
            label = "Negativo"
        else:
            label = "Neutro"

        # Mostra o resultado
        st.write("Texto traduzido:", texto_en)
        st.write("Sentimento:", label)
        st.write("Score compound:", score)

        # Etiqueta cada palavra com sua classe gramatical
        palavras = nltk.word_tokenize(texto_en)
        etiquetas = nltk.pos_tag(palavras)

        # Filtra só os verbos (tags da lista acima)
        st.write("Verbos encontrados:")
        achou = False
        for palavra, tag in etiquetas:
            if tag in tags_verbos:
                st.write(f"{palavra} → {tag}: {tags_verbos[tag]}")
                achou = True
        if not achou:
            st.write("Nenhum verbo encontrado.")
