import streamlit as st 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
import warnings
warnings.filterwarnings('ignore')


DB_FAISS_PATH = "vectorstore/db_faiss"
model_name = "qwen3:0.6b"

@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)
    return db

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template,input_variables=["context","question"])
    return prompt

def load_llm(model_name):
    llm = Ollama(model=model_name,temperature=0.5)
    return llm 

def main():
    st.title("MEDICAL BOT!!")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])
    
    prompt = st.chat_input("Pass your symptom or question here?")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role':'user','content':prompt})

        custom_prompt_template = """
        Use the pieces of information provided in the contect to answer user's questions.If you don't know the answer, just say don't know, don't try to make up an answer.Don't provide anything out of the context.
        Context: {context}
        Question: {question}
        Start the answer directly. No small talks please.
        """
        llm = load_llm(model_name=model_name)

        try: 
            vectorstore = get_vectorstore()
            if vectorstore is None:
                st.error("Failed to load the vector store")
            QA_Chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={'k':3}),
            return_source_documents=True,
            chain_type_kwargs={'prompt':set_custom_prompt(custom_prompt_template)})

            response = QA_Chain.invoke({'query':prompt})
            result = response["result"]
            source_documents = response["source_documents"]

            result_to_show=result 

            st.chat_message('assistant').markdown(result_to_show)
            st.session_state.messages.append({'role':'assistant','content':result_to_show})

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__=="__main__":
    main()