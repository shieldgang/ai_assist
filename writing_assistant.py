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

    def analyze_text(self, text):
        """Анализ текста"""
        # Статистика
        word_count = len(word_tokenize(text))
        sentence_count = len(sent_tokenize(text))
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        
        # Частотность слов
        words = [word.lower() for word in word_tokenize(text) if word.isalpha()]
        stop_words = set(stopwords.words('english'))
        filtered_words = [word for word in words if word not in stop_words]
        freq_dist = FreqDist(filtered_words)
        
        # Сложность текста
        complex_words = [word for word in filtered_words if len(word) > 6]
        complexity_ratio = len(complex_words) / len(filtered_words) if filtered_words else 0
        
        # Части речи
        pos_tags = nltk.pos_tag(words)
        pos_counts = Counter(tag for word, tag in pos_tags)
        
        return {
            "word_count": word_count,
            "sentence_count": sentence_count,
            "avg_sentence_length": avg_sentence_length,
            "top_words": freq_dist.most_common(10),
            "vocabulary_richness": len(set(words)) / len(words) if words else 0,
            "complexity_ratio": complexity_ratio,
            "pos_distribution": dict(pos_counts.most_common())
        }

    def grammar_check(self, text):
        """Проверка грамматики и стиля"""
        matches = self.tool.check(text)
        return [{
            "message": match.message,
            "category": match.category,
            "replacements": match.replacements[:3],
            "offset": match.offset,
            "length": match.length
        } for match in matches]

    def improve_sentence(self, sentence):
        """Улучшение предложения"""
        # Простая реализация - в реальном приложении можно использовать GPT или другие продвинутые модели
        improvements = [
            "Рассмотрите возможность сделать это предложение более выразительным: ",
            "Попробуйте перефразировать для большей ясности: ",
            "Для усиления воздействия: "
        ]
        
        return random.choice(improvements) + sentence.capitalize()

    def generate_ideas(self, project_id, num_ideas=5):
        """Генерация идей для развития сюжета"""
        project = next((p for p in self.projects if p["id"] == project_id), None)
        if not project:
            raise ValueError("Проект не найден")
        
        # Анализ последней главы
        last_chapter = project["chapters"][-1]["content"] if project["chapters"] else ""
        
        # Тематические идеи на основе жанра
        genre_ideas = {
            "fantasy": [
                "Обнаружение древнего артефакта с магическими свойствами",
                "Встреча с мифическим существом из местных легенд",
                "Раскрытие тайного заговора в королевском дворе",
                "Путешествие в забытое измерение",
                "Пробуждение древнего зла"
            ],
            "mystery": [
                "Обнаружение скрытой улики, меняющей направление расследования",
                "Неожиданное алиби ключевого подозреваемого",
                "Анонимное письмо с угрозами",
                "Исчезновение важного свидетеля",
                "Раскрытие связи между текущим делом и старым нераскрытым преступлением"
            ],
            "romance": [
                "Неловкая встреча на светском мероприятии",
                "Вынужденное сотрудничество в рабочем проекте",
                "Романтическое путешествие, которое меняет всё",
                "Вмешательство бывшего партнера",
                "Признание в чувствах в неподходящий момент"
            ]
        }
        
        # Выбор идей на основе жанра
        ideas = genre_ideas.get(project["genre"].lower(), [])
        if not ideas:
            ideas = [
                "Неожиданный поворот сюжета",
                "Развитие отношений между персонажами",
                "Раскрытие тайны из прошлого",
                "Конфликт с новым антагонистом",
                "Моральная дилемма для главного героя"
            ]
        
        return random.sample(ideas, min(num_ideas, len(ideas)))

    def character_analysis(self, project_id):
        """Анализ представленности персонажей"""
        project = next((p for p in self.projects if p["id"] == project_id), None)
        if not project:
            raise ValueError("Проект не найден")
        
        if not project["chapters"]:
            return {}
        
        # Объединяем весь текст проекта
        full_text = " ".join(chapter["content"] for chapter in project["chapters"])
        
        # Счетчик упоминаний персонажей
        character_counts = {}
        for character in project["characters"]:
            # Поиск упоминаний имени и возможных прозвищ
            count = len(re.findall(rf"\b{re.escape(character['name'])}\b", full_text, re.IGNORECASE))
            character_counts[character["name"]] = {
                "count": count,
                "role": character["role"],
                "mention_per_chapter": count / len(project["chapters"]) if project["chapters"] else 0
            }
        
        return character_counts

    def plot_character_presence(self, project_id):
        """Визуализация представленности персонажей"""
        analysis = self.character_analysis(project_id)
        if not analysis:
            print("Нет данных для визуализации")
            return
        
        names = list(analysis.keys())
        counts = [data["count"] for data in analysis.values()]
        roles = [data["role"] for data in analysis.values()]
        
        # Цвета по ролям
        color_map = {
            "protagonist": "gold",
            "antagonist": "crimson",
            "supporting": "skyblue"
        }
        colors = [color_map.get(role, "gray") for role in roles]
        
        plt.figure(figsize=(12, 6))
        plt.bar(names, counts, color=colors)
        plt.title("Упоминаемость персонажей")
        plt.ylabel("Количество упоминаний")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()

    def style_consistency_check(self, project_id):
        """Проверка стилевой согласованности глав"""
        project = next((p for p in self.projects if p["id"] == project_id), None)
        if not project or len(project["chapters"]) < 2:
            return {}
        
        # Векторизация текста глав
        vectorizer = TfidfVectorizer(stop_words='english')
        texts = [chapter["content"] for chapter in project["chapters"]]
        tfidf_matrix = vectorizer.fit_transform(texts)
        
        # Расчет попарной схожести
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # Средняя схожесть для каждой главы
        avg_similarities = []
        for i in range(similarity_matrix.shape[0]):
            # Исключаем сравнение с самим собой
            similarities = [sim for j, sim in enumerate(similarity_matrix[i]) if j != i]
            avg_similarities.append(np.mean(similarities) if similarities else 0)
        
        return {
            "similarity_matrix": similarity_matrix.tolist(),
            "chapter_similarities": avg_similarities
        }

    def find_repetitions(self, text, threshold=0.05):
        """Поиск повторяющихся слов и фраз"""
        words = [word.lower() for word in word_tokenize(text) if word.isalpha()]
        lemmas = [self.lemmatizer.lemmatize(word) for word in words]
        
        # Счетчик лемм
        lemma_counts = Counter(lemmas)
        total_words = len(words)
        
        # Находим слова, которые встречаются слишком часто
        repetitive_words = []
        for lemma, count in lemma_counts.items():
            frequency = count / total_words
            if frequency > threshold:
                repetitive_words.append({
                    "word": lemma,
                    "count": count,
                    "frequency": frequency
                })
        
        # Сортируем по частоте
        repetitive_words.sort(key=lambda x: x["frequency"], reverse=True)
        
        return repetitive_words

    def generate_dialogue(self, character1, character2, context=""):
        """Генерация диалога между персонажами"""
        traits1 = ", ".join(character1.get("traits", ["уверенный", "решительный"]))
        traits2 = ", ".join(character2.get("traits", ["саркастичный", "осторожный"]))
        
        prompt = f"""
        Персонаж 1: {character1['name']} ({traits1})
        Персонаж 2: {character2['name']} ({traits2})
        Контекст: {context or 'обсуждение важного вопроса'}
        
        Сгенерируйте естественный диалог между этими персонажами на 6-10 реплик.
        """
        
        # В реальном приложении здесь был бы вызов к API GPT
        dialogues = [
            [
                f"{character1['name']}: Мы должны действовать немедленно!",
                f"{character2['name']}: Подожди, давай сначала обдумаем все варианты.",
                f"{character1['name']}: У нас нет времени на раздумья!",
                f"{character2['name']}: Поспешные решения приведут к ошибкам.",
                f"{character1['name']}: Иногда риск оправдан...",
                f"{character2['name']}: Я предлагаю компромисс."
            ],
            [
                f"{character1['name']}: Почему ты мне не сказал об этом раньше?",
                f"{character2['name']}: Ты бы не понял.",
                f"{character1['name']}: Ты даже не дал мне шанса!",
                f"{character2['name']}: Прошлый опыт подсказывает, что я был прав.",
                f"{character1['name']}: Люди меняются...",
                f"{character2['name']}: Может быть. Докажи."
            ],
            [
                f"{character1['name']}: Я видел нечто невероятное!",
                f"{character2['name']]: Опять твои фантазии?",
                f"{character1['name']]: На этот раз это реально!",
                f"{character2['name']]: Ладно, я слушаю...",
                f"{character1['name']]: Это изменит всё!",
                f"{character2['name']]: Говори уже наконец!"
            ]
        ]
        
        return random.choice(dialogues)

    def plot_text_complexity(self, project_id):
        """Визуализация сложности текста по главам"""
        project = next((p for p in self.projects if p["id"] == project_id), None)
        if not project or len(project["chapters"]) < 2:
            print("Недостаточно данных для визуализации")
            return
        
        complexities = []
        for chapter in project["chapters"]:
            analysis = self.analyze_text(chapter["content"])
            complexities.append(analysis["complexity_ratio"])
        
        chapter_numbers = [f"Глава {i+1}" for i in range(len(complexities))]
        
        plt.figure(figsize=(12, 6))
        plt.plot(chapter_numbers, complexities, 'o-')
        plt.title("Изменение сложности текста по главам")
        plt.xlabel("Глава")
        plt.ylabel("Коэффициент сложности")
        plt.ylim(0, 0.5)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()

 
# Пример использования
if __name__ == "__main__":
    assistant = WritingAssistant()
    
    # Создание проекта
    if not assistant.projects:
        project = assistant.create_project("Потерянное королевство", "fantasy", "История о забытом магическом королевстве")
    
    # Добавление персонажей
    project_id = assistant.projects[0]["id"]
    assistant.add_character(project_id, "Элдан", "protagonist", "Молодой крестьянин, обнаруживший магические способности")
    assistant.add_character(project_id, "Моргана", "antagonist", "Темная колдунья, стремящаяся к власти")
    
    # Добавление главы
    chapter_text = """
    Элдан шел по темному лесу, чувствуя, как магия пульсирует в его жилах. 
    Он не понимал, откуда у него эти способности, но знал, что должен найти ответы. 
    Внезапно перед ним появилась фигура в черном плаще. Это была Моргана, ее глаза сверкали зловещим светом.
    "Ты опоздал, мальчик," - прошипела она, поднимая руки. Элдан почувствовал, как сжимается воздух вокруг него.
    """
    assistant.add_chapter(project_id, "Пробуждение сил", chapter_text)
    
    # Анализ текста
    analysis = assistant.analyze_text(chapter_text)
    print("\nАнализ текста главы:")
    print(f"Слов: {analysis['word_count']}, Предложений: {analysis['sentence_count']}")
    print(f"Средняя длина предложения: {analysis['avg_sentence_length']:.1f} слов")
    print("Частые слова:", ", ".join(word for word, count in analysis['top_words']))
    
    # Проверка грамматики
    errors = assistant.grammar_check(chapter_text)
    print(f"\nНайдено грамматических ошибок: {len(errors)}")
    if errors:
        print("Первая ошибка:", errors[0]["message"])
    
    # Генерация идей
    ideas = assistant.generate_ideas(project_id)
    print("\nИдеи для развития сюжета:")
    for i, idea in enumerate(ideas, 1):
        print(f"{i}. {idea}")
    
    # Анализ персонажей
    char_analysis = assistant.character_analysis(project_id)
    print("\nУпоминаемость персонажей:")
    for char, data in char_analysis.items():
        print(f"- {char}: {data['count']} упоминаний")
    
    # Генерация диалога
    eldan = assistant.projects[0]["characters"][0]
    morgana = assistant.projects[0]["characters"][1]
    dialogue = assistant.generate_dialogue(eldan, morgana, "Конфронтация в лесу")
    print("\nПример диалога:")
    for line in dialogue:
        print(line)
     # Визуализация
    assistant.plot_character_presence(project_id)