from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Step 3: Choose the model
model_name = "facebook/blenderbot-400M-distill"

# Step 4: Load model and tokenizer
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 5.1: Initialize conversation history
conversation_history = []

print("Chatbot is ready! Type your message (Ctrl+C to exit).")

# Step 6: Chat loop
while True:
    # Step 5.2: Encode conversation history as a string
    history_string = "\n".join(conversation_history)

    # Step 5.3: Get user input
    input_text = input("> ")

    # Step 5.4: Tokenize input and conversation history
    inputs = tokenizer.encode_plus(
        history_string,
        input_text,
        return_tensors="pt"
    )

    # Step 5.5: Generate response with improved settings
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.2
    )

    # Step 5.6: Decode the output
    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    # Display chatbot response
    print(response)

    # Step 5.7: Update conversation history
    conversation_history.append(input_text)
    conversation_history.append(response)
