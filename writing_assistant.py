import re
import json
import os
import random
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.probability import FreqDist
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import language_tool_python


# Загрузка ресурсов NLTK
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

class WritingAssistant:
    def __init__(self, data_file="writing_projects.json"):
        self.data_file = data_file
        self.projects = []
        self.tool = language_tool_python.LanguageTool('en-US')
        self.lemmatizer = WordNetLemmatizer()
        self.load_data()

    def load_data(self):
        """Загрузка проектов из файла"""
        if os.path.exists(self.data_file):
            with open(self.data_file) as f:
                self.projects = json.load(f)
    
    def save_data(self):
        """Сохранение проектов в файл"""
        with open(self.data_file, "w") as f:
            json.dump(self.projects, f, indent=2)
    
    def create_project(self, title, genre, description=""):
        """Создание нового проекта"""
        project = {
            "id": len(self.projects) + 1,
            "title": title,
            "genre": genre,
            "description": description,
            "chapters": [],
            "characters": [],
            "notes": [],
            "created_at": datetime.now().isoformat()
        }
        self.projects.append(project)
        self.save_data()
        return project

    def add_chapter(self, project_id, title, content):
        """Добавление главы"""
        project = next((p for p in self.projects if p["id"] == project_id), None)
        if not project:
            raise ValueError("Проект не найден")
        
        chapter = {
            "id": len(project["chapters"]) + 1,
            "title": title,
            "content": content,
            "created_at": datetime.now().isoformat(),
            "modified_at": datetime.now().isoformat()
        }
        
        project["chapters"].append(chapter)
        self.save_data()
        return chapter

    def add_character(self, project_id, name, role, description=""):
        """Добавление персонажа"""
        project = next((p for p in self.projects if p["id"] == project_id), None)
        if not project:
            raise ValueError("Проект не найден")
        
        character = {
            "id": len(project["characters"]) + 1,
            "name": name,
            "role": role,  # protagonist, antagonist, supporting
            "description": description,
            "traits": []
        }
        
        project["characters"].append(character)
        self.save_data()
        return character