import streamlit as st
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from deep_translator import GoogleTranslator, MyMemoryTranslator

# Baixa os recursos do NLTK (léxico do VADER e modelo de tokenização)
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('punkt_tab')

# Título do app
st.title("Análise de Sentimentos em Português")

# Entrada: o usuário digita o texto em português
texto = st.text_area("Digite a avaliação do cliente (em português):")

# Botão para analisar
if st.button("Analisar"):
    if texto.strip() == "":
        st.warning("Digite um texto antes de analisar.")
    else:
        # ATIVIDADE 1 - Tokenização: separa o texto em palavras individuais
        tokens = word_tokenize(texto, language='portuguese')

        # ATIVIDADE 2 - Frequência: deixa tudo minúsculo e remove a pontuação
        palavras = [t.lower() for t in tokens if t.isalpha()]

        # Conta quantas vezes cada palavra aparece
        frequencia = FreqDist(palavras)

        # Traduz o texto para inglês (o VADER só funciona em inglês)
        try:
            texto_en = GoogleTranslator(source='pt', target='en').translate(texto)
        except Exception:
            # Se o Google bloquear, tenta o MyMemory
            texto_en = MyMemoryTranslator(source='pt-BR', target='en-US').translate(texto)

        # Calcula as pontuações de sentimento
        sia = SentimentIntensityAnalyzer()
        scores = sia.polarity_scores(texto_en)
        compound = scores['compound']

        # Define o label pela pontuação compound
        if compound >= 0.05:
            label = "Positivo"
        elif compound <= -0.05:
            label = "Negativo"
        else:
            label = "Neutro"

        # Mostra os resultados
        st.write("Tokens:", tokens)
        st.write("Frequência das palavras (top 10):", frequencia.most_common(10))
        st.write("Texto traduzido:", texto_en)
        st.write("Sentimento:", label)
        st.write("Pontuação compound:", compound)
