from flask import Flask, request
from flask_cors import CORS
import json
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load chatbot model and tokenizer
model_name = "facebook/blenderbot-400M-distill"
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Store conversation history
conversation_history = []


@app.route('/')
def home():
    return "Chatbot backend is running!"


@app.route('/chatbot', methods=['POST'])
def handle_prompt():
    # Read prompt from HTTP request body
    data = request.get_data(as_text=True)
    data = json.loads(data)
    input_text = data['prompt']

    # Create conversation history string
    history = "\n".join(conversation_history)

    # Tokenize the input text and history
    inputs = tokenizer.encode_plus(
        history,
        input_text,
        return_tensors="pt"
    )

    # Generate response (improved settings, safer than max_length)
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.2
    )

    # Decode the response
    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    # Update conversation history
    conversation_history.append(input_text)
    conversation_history.append(response)

    return response


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)
