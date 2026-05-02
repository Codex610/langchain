from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

## Chat template
chat_template = ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

## Load chat history properly
with open('chat_history.txt') as f:
    lines = f.readlines()

# Example format assumption:
# Human: Hi
# AI: Hello
for line in lines:
    if line.startswith("Human:"):
        chat_history.append(HumanMessage(content=line.replace("Human:", "").strip()))
    elif line.startswith("AI:"):
        chat_history.append(AIMessage(content=line.replace("AI:", "").strip()))

## create prompt
prompt = chat_template.invoke({'chat_history':chat_history,'query':'where is my refund'})

print(prompt)