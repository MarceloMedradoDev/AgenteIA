# import de ferramentas necessárias

# o PyPDFDirectoryLoader, você passa para ele uma pasta e ele carrega todos os arquivos pdf da pasta em texto
from langchain_community.document_loaders import PyPDFDirectoryLoader
# o RecursiveCharacterTextSplitter vai percorrer o nosso documento e dividi-lo em chunks 
from langchain.text_splitter import RecursiveCharacterTextSplitter
# 
from langchain_chroma.vectorstores import Chroma
# puxamos isso para fazer o processo de embedding, no caso para transformar as strings da base de conhecimento em vetores de números
from langchain_openai import OpenAIEmbeddings
# serve para puxar a chave de API do arquivo ".env"
from dotenv import load_dotenv

load_dotenv()

PASTA_BASE = "base"

# Função para criar o banco de dados
def criar_db():
    
    # carregar os documentos
    documents = dowload_documents()     
    # dividir o documento em blocos, no caso esses serão os chunks
    chunks = divide_chunks(documents)
    # vetorizar os chunks com o processo de embedding, tranformar os chunks em vetores numéricos
    vetorize_chunks(chunks)
    
# essa função vai precisar ler todos os documentos pdf da pasta base e criar uma lista.     
def dowload_documents():
    # aqui estamos passando para dowloader para carregar a pasta que temos a nossa base de conhecimento
    dowloader = PyPDFDirectoryLoader(PASTA_BASE)
    # estamos passando para dentro de documentos os documentos carregados
    documents = dowloader.load()
    return  documents

# 
def divide_chunks(documents):
    divider_documents = RecursiveCharacterTextSplitter(
        # quantidade de caracteres dentro de um chunk
        chunk_size = 2000,
        # isso vai fazer com que em cada chunk diferente, o chunk seguinte busque determinada qnt de carac no chunk anterior, para ter uma resposta mais completa, evitando cortes
        chunk_overlap = 500,
        # qual a função que ele vai usar para definir a quantidade de caracteres, que é a len padrão do python
        length_function = len,
        # serve para verificação posterior de inicio de cada chunk
        add_start_index = True
    )
    chunks = divider_documents.split_documents(documents)  
    # print(len(chunks)) - assim podemos ver a quantidade de chunks que temos 
    return chunks

def vetorize_chunks(chunks):
    # serve para criar o banco de dados com os chunks e com o processo de embedding da OPENAI, o persist é para gerar a pasta com o banco de dados, onde ela vai ficar no caso
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")
    print("banco de dados criado")
    
    
#Chamando a função do banco de dados
criar_db()