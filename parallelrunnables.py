from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file


from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableLambda , RunnablePassthrough

# Runnableparallel
#Model
model = ChatGroq(
    model="openai/gpt-oss-120b"
)

output_parser=StrOutputParser()


# two prompts
short_prompt = ChatPromptTemplate.from_template("Write a short poem about {topic}.")

detailed_prompt = ChatPromptTemplate.from_template("Write a detailed essay about {topic}.")

#input
topic = "Machine Learning"


chain = RunnableParallel({
    "short": RunnableLambda(lambda x: x['short']) | short_prompt | model | output_parser,
    "detailed": RunnableLambda(lambda x: x['detailed']) | detailed_prompt | model | output_parser
})

result=chain.invoke({
    "short": {"topic": "Machine Learning"},
    "detailed": {"topic": "Deep Learning"}
})
print(result['short'])
print(result['detailed'])
