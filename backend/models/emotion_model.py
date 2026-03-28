from transformers import pipeline
import torch
import numpy as np
import warnings
import urllib3
import re

warnings.filterwarnings('ignore')
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# We'll use a pre-trained emotion detection transformer model covering angry, disgust, fear, joy, neutral, sadness, surprise
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

class AdvancedEmotionModel:
    def __init__(self):
        # Determine device
        self.device = 0 if torch.cuda.is_available() else -1
        
        print(f"Loading transformer model {MODEL_NAME} on device {self.device}...")
        # Note: In transformers v4.30+, 'top_k=None' is replacing 'return_all_scores=True'
        self.classifier = pipeline("text-classification", model=MODEL_NAME, top_k=None, device=self.device)
        print("Transformer loaded.")

    def get_intensity(self, max_score: float) -> str:
        if max_score > 0.8:
            return "High"
        elif max_score > 0.5:
            return "Medium"
        return "Low"

    def predict(self, text: str) -> dict:
        # returns [[{'label': 'anger', 'score': 0.001}, ...]]
        results = self.classifier(text)[0]
        
        confidences = {res['label']: round(res['score'] * 100, 2) for res in results}
        
        # Sort to find highest overall
        sorted_emotions = sorted(results, key=lambda x: x['score'], reverse=True)
        primary = sorted_emotions[0]['label']
        max_score = sorted_emotions[0]['score']
        
        emotions_set = set()
        
        # 1. Check full sentence tail probabilities
        for res in sorted_emotions:
            if res['score'] >= 0.15:
                emotions_set.add(res['label'])
                
        # 2. NLP Clause Chunking for explicit Mixed Emotions
        # Split text by contrasting conjunctions/punctuation
        clauses = re.split(r'\bbut\b|\band\b|\bhigher\b|\balso\b|,|\.|;|!', text.lower())
        for clause in clauses:
            clause = clause.strip()
            # Only analyze clauses that are essentially full phrases
            if len(clause.split()) >= 3:
                clause_res = self.classifier(clause)[0]
                top_clause = max(clause_res, key=lambda x: x['score'])
                
                # If a clause strongly points to a specific sentiment on its own, include it
                if top_clause['score'] > 0.4 and top_clause['label'] != 'neutral':
                    emotions_set.add(top_clause['label'])
                    
        emotions = list(emotions_set)
        if not emotions:
            emotions = [primary]
            
        intensity = self.get_intensity(max_score)
        
        return {
            "emotions": emotions,
            "confidences": confidences,
            "primary_emotion": primary,
            "intensity": intensity
        }

    def explain(self, text: str) -> dict:
        """
        Calculates feature importance by ablating individual words.
        If removing a word drops the primary emotion score drastically, 
        that word is highly important. (A lightweight SHAP alternative).
        """
        words = text.split()
        if len(words) <= 1:
             return {words[0]: 1.0} if words else {}
             
        base_pred = self.classifier(text)[0]
        primary_label = max(base_pred, key=lambda x: x['score'])['label']
        base_score = max(base_pred, key=lambda x: x['score'])['score']
        
        importance = {}
        for i, word in enumerate(words):
            # Text without the word
            masked_text = " ".join(words[:i] + words[i+1:])
            if not masked_text.strip():
                continue
            
            new_pred = self.classifier(masked_text)[0]
            # Find the score of the same primary label
            new_score = next((x['score'] for x in new_pred if x['label'] == primary_label), 0)
            
            # Drop in score = importance of the word (prevent negatives for UI)
            drop = max(0, base_score - new_score)
            importance[word] = round(drop * 100, 2)
            
        return importance
