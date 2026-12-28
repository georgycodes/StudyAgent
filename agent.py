import ast
import operator

from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

# ---------- The tool: plain Python ----------
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.operand))
    raise ValueError("only numbers and + - * / are allowed")


def calculator(expression):
    try:
        return {"result": evaluate(ast.parse(expression, mode="eval").body)}
    except Exception as e:
        return {"error": str(e)}


# ---------- Describe the tool to the model ----------
calculator_declaration = {
    "name": "calculator",
    "description": "Does exact arithmetic. Use it for any calculation.",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "e.g. 45 * (12 + 3)"}
        },
        "required": ["expression"],
    },
}

client = genai.Client()  # reads GEMINI_API_KEY
config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=[calculator_declaration])]
)

question = "What is 4827 * 3961?"
history = [types.Content(role="user", parts=[types.Part(text=question)])]

# Call 1: the model asks for a tool
response = client.models.generate_content(model=MODEL, contents=history, config=config)

if not response.function_calls:
    print("No tool used:", response.text)
else:
    history.append(response.candidates[0].content)  # remember what the model asked

    results = []
    for call in response.function_calls:
        print("Model asked for:", call.name, call.args)
        output = calculator(**call.args)  # MY code runs the tool
        print("Tool returned:", output)
        results.append(types.Part(function_response=types.FunctionResponse(
            id=call.id, name=call.name, response=output)))

    history.append(types.Content(role="user", parts=results))

    # Call 2: the model reads the result and answers
    final = client.models.generate_content(model=MODEL, contents=history, config=config)
    print("Answer:", final.text)
