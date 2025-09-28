import os
from dotenv import load_dotenv
load_dotenv()  # loads the .env file contents into environment variables

gemini_api_key = os.getenv("GEMINI_API_KEY")
from google import genai

def classify_with_gemini(question: str) -> str:
    # Initialize the Gemini client (API key must be set in GEMINI_API_KEY env variable)
    client = genai.Client()

    # Prompt instructions to classify only
    prompt = (
        "Classify the following question into one of the categories: factual, opinion, or math.\n\n"
        f"Question: {question}\nAnswer with exactly one word: factual, opinion, or math."
    )

    # Call the Gemini 2.5 Flash model for classification
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    category = response.text.strip().lower()
    return category

def generate_response_with_gemini(category: str, question: str) -> str:
    client = genai.Client()
    if category == 'factual':
        prompt = f"Provide a factual answer to this question:\n{question}"
    elif category == 'opinion':
        prompt = f"Provide an opinionated response to this question:\n{question}"
    elif category == 'math':
        prompt = f"Solve this math problem:\n{question}"
    else:
        return "Sorry, I couldn't classify the question properly."

    # Call the Gemini model to generate an answer
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text.strip()

def main():
    question = input("Enter your question: ")
    category = classify_with_gemini(question)
    print(f"Classified as: {category}")
    answer = generate_response_with_gemini(category, question)
    print(f"Response:\n{answer}")

if __name__ == "__main__":
    main()
