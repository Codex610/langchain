from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage


model = ChatOllama(
    model="mistral",
    temperature=0.7
)

chat_history = [
    SystemMessage(content='You are a helpful AI Assistant')
]

while True:
    user_input = input("You: ")
    chat_history.append(HumanMessage(content=user_input))
    
    if user_input.lower() == "exit":
        break

    result = model.invoke(user_input)
    chat_history.append(AIMessage(content=result.content))
    print("AI:", result.content)

print(chat_history)