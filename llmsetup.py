from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS 
from langchain_huggingface import HuggingFaceEmbeddings
import os 
from dotenv import load_dotenv
load_dotenv()
# Step1 - Setting up LLM
model_name = "qwen3:0.6b"

# '''
# llm=CTransformers(model="model/llama-2-7b-chat.ggmlv3.q4_0.bin",
#                   model_type="llama",
#                   config={'max_new_tokens':512,
#                           'temperature':0.8})
# '''
def load_llm(model_name):
    llm = Ollama(model=model_name,temperature=0.5)
    return llm


#Step2 - Connect LLM and FAISS and Create Chain

custom_prompt_template = """
Us ethe pieces of information provided in the contect to answer user's questions.
If you don't know the answer, just say don't know, don't try to make up an answer.
Don't provide anything out of the context.

Context: {context}
Question: {question}

Start the answer directly. No small talks please.
"""
def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context","question"])
    return prompt

## load database
DB_FAISS_PATH = "vectorstore/db_faiss" 
embedding_model= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)


## create QA chain
QA_Chain = RetrievalQA.from_chain_type(
    llm=load_llm(model_name=model_name),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k':3}),
    return_source_documents=True,
    chain_type_kwargs={'prompt':set_custom_prompt(custom_prompt_template)}
)

## Invoke with simple query
user_query = input("Write Query Here: ")
response = QA_Chain.invoke({'query':user_query})
print(response["result"])
print(response["source_documents"])

