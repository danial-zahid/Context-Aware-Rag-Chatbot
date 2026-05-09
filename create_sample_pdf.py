# =====================================================
# create_sample_pdf.py
# =====================================================
# Run this script once to create a sample PDF in the
# documents/ folder for testing the chatbot.
#
# Usage: python create_sample_pdf.py
# Requires: pip install fpdf2
# =====================================================

import os
from fpdf import FPDF


def create_sample_pdf(output_path: str = "documents/sample.pdf"):
    """Create a sample educational PDF about AI and Machine Learning."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ---- Page 1: Introduction ----
    pdf.add_page()
    pdf.set_font("Helvetica", "B", size=22)
    pdf.cell(0, 15, "Introduction to Artificial Intelligence", ln=True, align="C")
    pdf.set_font("Helvetica", size=11)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "What is Artificial Intelligence?", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Artificial Intelligence (AI) is the simulation of human intelligence in machines "
        "that are programmed to think and learn. AI systems can perform tasks that normally "
        "require human intelligence, such as visual perception, speech recognition, "
        "decision-making, and language understanding."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "History of AI", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "The concept of AI dates back to the 1950s when Alan Turing proposed the Turing Test "
        "as a measure of machine intelligence. In 1956, John McCarthy coined the term "
        "'Artificial Intelligence' at the Dartmouth Conference. Since then, AI has experienced "
        "periods of rapid growth and setbacks (known as AI winters). Modern AI was revolutionized "
        "by the advent of deep learning and large datasets in the 2010s."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Types of AI", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "1. Narrow AI (Weak AI): Designed for specific tasks. Examples include Siri, "
        "recommendation systems, and image classifiers.\n\n"
        "2. General AI (Strong AI): Hypothetical AI that can perform any intellectual task "
        "a human can do. This does not yet exist.\n\n"
        "3. Superintelligence: A theoretical AI that surpasses human intelligence in every field."
    )

    # ---- Page 2: Machine Learning ----
    pdf.add_page()
    pdf.set_font("Helvetica", "B", size=18)
    pdf.cell(0, 12, "Machine Learning", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Machine Learning (ML) is a subset of AI that enables computers to learn from data "
        "without being explicitly programmed. Instead of following hardcoded rules, ML algorithms "
        "identify patterns in data and make decisions with minimal human intervention."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Types of Machine Learning", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Supervised Learning: The model is trained on labeled data (input-output pairs). "
        "The algorithm learns to map inputs to outputs. Examples: linear regression, "
        "decision trees, support vector machines (SVM).\n\n"
        "Unsupervised Learning: The model finds hidden patterns in unlabeled data. "
        "Examples: K-means clustering, principal component analysis (PCA).\n\n"
        "Reinforcement Learning: An agent learns by interacting with an environment and "
        "receiving rewards or penalties. Examples: game-playing AI like AlphaGo."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Popular Machine Learning Algorithms", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "- Linear Regression: Predicts continuous values (e.g., house prices).\n"
        "- Logistic Regression: Binary classification (e.g., spam detection).\n"
        "- Decision Trees: Tree-structured model for classification and regression.\n"
        "- Random Forest: Ensemble of decision trees for better accuracy.\n"
        "- Neural Networks: Inspired by the human brain, used for complex patterns.\n"
        "- k-Nearest Neighbors (kNN): Classifies based on closest training examples.\n"
        "- Support Vector Machines (SVM): Finds optimal boundary between classes."
    )

    # ---- Page 3: Deep Learning ----
    pdf.add_page()
    pdf.set_font("Helvetica", "B", size=18)
    pdf.cell(0, 12, "Deep Learning", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Deep Learning is a subfield of Machine Learning that uses artificial neural networks "
        "with many layers (hence 'deep'). These networks automatically learn representations "
        "of data with multiple levels of abstraction."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Neural Network Architecture", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Input Layer: Receives raw data (e.g., pixel values of an image).\n\n"
        "Hidden Layers: Intermediate layers that extract features. More layers = deeper network.\n\n"
        "Output Layer: Produces the final prediction (e.g., class probabilities).\n\n"
        "Neurons: Individual processing units connected by weighted edges. Each neuron applies "
        "an activation function (e.g., ReLU, sigmoid) to its input."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Popular Deep Learning Architectures", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "CNN (Convolutional Neural Networks): Specialized for image processing. "
        "Used in image classification, object detection, and facial recognition.\n\n"
        "RNN (Recurrent Neural Networks): Designed for sequential data like text and time series. "
        "Has memory of previous inputs.\n\n"
        "LSTM (Long Short-Term Memory): Improved RNN that handles long-term dependencies. "
        "Used in language translation and speech recognition.\n\n"
        "Transformers: Modern architecture using attention mechanisms. "
        "Powers GPT, BERT, and other large language models."
    )

    # ---- Page 4: NLP and LLMs ----
    pdf.add_page()
    pdf.set_font("Helvetica", "B", size=18)
    pdf.cell(0, 12, "Natural Language Processing (NLP)", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Natural Language Processing (NLP) is a branch of AI focused on the interaction "
        "between computers and human language. It enables machines to read, understand, "
        "and generate human text."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Key NLP Tasks", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "- Text Classification: Categorizing text (e.g., sentiment analysis, spam detection).\n"
        "- Named Entity Recognition (NER): Identifying entities like names, places, dates.\n"
        "- Machine Translation: Translating between languages (e.g., Google Translate).\n"
        "- Question Answering: Answering questions based on given text passages.\n"
        "- Text Summarization: Condensing long documents into shorter summaries.\n"
        "- Text Generation: Producing coherent text from prompts."
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", size=14)
    pdf.cell(0, 10, "Large Language Models (LLMs)", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "Large Language Models (LLMs) are AI models trained on massive text datasets. "
        "They can generate, summarize, translate, and answer questions about text.\n\n"
        "Famous LLMs include:\n"
        "- GPT-4 (OpenAI): Powers ChatGPT.\n"
        "- LLaMA (Meta): Open-source model family.\n"
        "- Mistral: Efficient open-source LLM, used in this chatbot.\n"
        "- Gemma (Google): Lightweight open LLM.\n"
        "- Claude (Anthropic): Safety-focused LLM.\n\n"
        "Retrieval-Augmented Generation (RAG) extends LLMs by first retrieving relevant "
        "documents before generating an answer, reducing hallucinations and improving accuracy."
    )

    # ---- Page 5: Applications ----
    pdf.add_page()
    pdf.set_font("Helvetica", "B", size=18)
    pdf.cell(0, 12, "Real-World AI Applications", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7,
        "AI is transforming virtually every industry. Here are key application areas:"
    )
    pdf.ln(4)

    applications = [
        ("Healthcare", "AI assists in disease diagnosis from medical images, drug discovery, "
         "personalized treatment plans, and predicting patient outcomes."),
        ("Finance", "Fraud detection, algorithmic trading, credit scoring, customer service "
         "chatbots, and risk assessment use AI extensively."),
        ("Transportation", "Self-driving cars use computer vision, sensor fusion, and deep "
         "learning to navigate roads safely without human input."),
        ("Education", "Personalized learning systems adapt to each student's pace. "
         "AI tutors provide immediate feedback and identify knowledge gaps."),
        ("Customer Service", "Chatbots handle millions of customer queries simultaneously, "
         "reducing wait times and operational costs."),
    ]

    for title, desc in applications:
        pdf.set_font("Helvetica", "B", size=13)
        pdf.cell(0, 9, title, ln=True)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, desc)
        pdf.ln(3)

    # Save the PDF
    pdf.output(output_path)
    print(f"✅ Sample PDF created: {output_path}")
    print(f"   Pages: 5")
    print(f"   Topics: AI, ML, Deep Learning, NLP, LLMs, Applications")


if __name__ == "__main__":
    create_sample_pdf()
