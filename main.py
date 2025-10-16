from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
# para carregar as variáveis de ambiente OpenAI
load_dotenv()
# esse é o caminho do banco de dados 
CAMINHO_DB = "db"

# esse é o prompt da inteligência artificial
prompt_template = """
Responda a pergunta do usuário:
{question_user}

com base nessas informações:

{base_conhecimento}
"""

def perguntar():
    question_user = input("Escreva sua pergunta: ")

    # carregar banco de dados / funcap de embbeding
    function_embedding = OpenAIEmbeddings()
    # persist_directory é o caminho do banco de dados, o chorma sempre vai pedir isso e pede também a função que faz o processo de embedding
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=function_embedding )

    # comparar a pergunta do user (embedding) com o meu banco de dados, esse "similarity", faz essa busca com uma nota de relevância com base
    # na pergunta feita com o vetor que ele vai encontrar no banco de dados, essa nota vai de 0/1, conseguimos ajustar quanto queremos aceitar 
    # de resposta com base no score.
    # o "k" diz quantas respostas vamos receber como resposta, como estamos passando chunks na base de conhecimento, vamos falar a qnt que precisamos
    resultados = db.similarity_search_with_relevance_scores(question_user, k=3)
    # se o score de relevância for igual a 0 ou se o melhor resultado que é o de índicie 0 e o score que é o segundo item da tupla, tiver um score
    # menor que 0.7
    if len(resultados) == 0 or resultados[0][1] < 0.7:
        print("Não foi possível encontrar sua resposta de acordo com a base")
        return
    
    # aqui temos uma lista para inserir os textos da resposta do bot
    textos_resultados = []
    # nesse laço vamos buscar os elementos dentro da resposta da IA, passando que texto é igual a page content da resposta, que é o que divide cada chunk
    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultados.append(texto)
    
    # quando usamos .join em uma lista ele vai juntar todos os elementos da lista com o separador
    base_conhecimento = "\n\n----\n\n".join(textos_resultados)
    # vamos usar o langchain para ter o template do prompt
    prompt = ChatPromptTemplate.from_template(prompt_template)
    # precisamos passar para o prompt o que está nele como parámetro
    prompt = prompt.invoke({"question_user": question_user, "base_conhecimento": base_conhecimento})
    
    # aqui vai o modelo que você quer de resposta
    modelo = ChatOpenAI()
    textos_resposta = modelo.invoke(prompt).content
    print("Rsposta da IA: ", textos_resposta)
    # nesses prints vai retornar uma tupla, primeiro o print do resultado é o chunk com a resposta que ele achou mais relevante em relação apergunta
    # print(resultados)
    # nesse retorna a quantidade em relevância da resposta.
    # print(len(resultados))

print(perguntar())