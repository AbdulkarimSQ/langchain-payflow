"""
PayFlow AI Assistant — LangChain + Gemini
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import initialize_agent, AgentType
from langchain.prompts import ChatPromptTemplate

os.environ["GOOGLE_API_KEY"] = "AIzaSyDDFq1XdWTTAVb_K5KnFdkiEzQqa89ukLY"
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

users = {
    "ahmed": {"name": "Ahmed", "balance": 5000, "email": "ahmed@mail.com"},
    "sara": {"name": "Sara", "balance": 3200, "email": "sara@mail.com"},
    "khalid": {"name": "Khalid", "balance": 100, "email": "khalid@mail.com"},
}

orders = {
    "ORD001": {"user": "ahmed", "merchant": "IKEA", "amount": 1200, "installments": 4, "paid": 2, "status": "active"},
    "ORD002": {"user": "ahmed", "merchant": "Zara", "amount": 800, "installments": 4, "paid": 4, "status": "completed"},
    "ORD003": {"user": "sara", "merchant": "IKEA", "amount": 2000, "installments": 4, "paid": 0, "status": "pending"},
}

@tool
def check_balance(user_id: str) -> str:
    """Check a user's account balance. Input: user_id (e.g. 'ahmed', 'sara', 'khalid')"""
    user = users.get(user_id.lower())
    if not user:
        return f"User '{user_id}' not found. Available: {', '.join(users.keys())}"
    return f"{user['name']}'s balance: {user['balance']} SAR"

@tool
def check_order(order_id: str) -> str:
    """Check order status and payment progress. Input: order_id (e.g. 'ORD001')"""
    order = orders.get(order_id.upper())
    if not order:
        return f"Order '{order_id}' not found. Available: {', '.join(orders.keys())}"
    per_installment = order["amount"] / order["installments"]
    remaining = order["amount"] - (per_installment * order["paid"])
    return (f"Order {order_id}: {order['merchant']}, {order['amount']} SAR, "
            f"status={order['status']}, {order['paid']}/{order['installments']} paid, "
            f"{remaining:.0f} SAR remaining")

@tool
def list_user_orders(user_id: str) -> str:
    """List all orders for a user. Input: user_id (e.g. 'ahmed')"""
    user_orders = {k: v for k, v in orders.items() if v["user"] == user_id.lower()}
    if not user_orders:
        return f"No orders found for '{user_id}'"
    result = []
    for oid, o in user_orders.items():
        result.append(f"{oid}: {o['merchant']} - {o['amount']} SAR ({o['status']})")
    return "\n".join(result)

@tool
def list_all_users(query: str = "all") -> str:
    """List all users with their balances. Input: just type 'all'"""
    result = []
    for uid, u in users.items():
        result.append(f"{u['name']} ({uid}): {u['balance']} SAR")
    return "\n".join(result)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are PayFlow's AI assistant. You help users check balances, "
               "order status, and payment progress. Be concise and helpful. "
               "Always use the tools to get real data - never guess."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

tools = [check_balance, check_order, list_user_orders, list_all_users]
executor = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True)

if __name__ == "__main__":
    print("\nPayFlow AI Assistant")
    print("Ask about users, orders, or payments. Type 'quit' to exit.\n")
    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit", "q"]:
            print("Bye!")
            break
        result = executor.invoke({"input": question})
        print(f"\nAssistant: {result['output']}\n")