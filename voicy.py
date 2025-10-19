import os
import re
from typing import List, Dict, Tuple, Any
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import get_buffer_string
from operator import itemgetter

from chromadb.config import Settings
import shutil
import streamlit as st
import io
from openai import OpenAI

from audiorecorder import audiorecorder

load_dotenv()

client = OpenAI()


class ChromaDBManager:
    """
    Manages ChromaDB initialization and operations.
    """

    def __init__(self, persist_directory: str):
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        self.embedding_function = OpenAIEmbeddings()

    def create_or_load_db(self, collection_name: str = "document_collection") -> Chroma:
        """Creates a new ChromaDB instance or loads existing one."""
        try:
            vector_store = Chroma(
                collection_name=collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_directory,
            )
            print(f"Successfully initialized ChromaDB collection: {collection_name}")
            try:
                collection_size = len(vector_store.get()["ids"]) if vector_store.get() else 0
                print(f"Collection size: {collection_size} documents")
            except:
                print("New collection created")
            return vector_store
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            return None

    def reset_database(self):
        """Resets the database by removing all data."""
        try:
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
                os.makedirs(self.persist_directory, exist_ok=True)
                print(f"Reset database at {self.persist_directory}")
        except Exception as e:
            print(f"Error resetting database: {e}")


class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )

    def load_pdfs(self, pdf_directory: str) -> List[Document]:
        """Load PDF documents from a directory."""
        try:
            if not os.path.exists(pdf_directory):
                st.error(f"Directory does not exist: {pdf_directory}")
                return []
            pdf_files = [f for f in os.listdir(pdf_directory) if f.endswith(".pdf")]
            if not pdf_files:
                st.warning("No PDF files found in directory")
                return []
            loader = DirectoryLoader(pdf_directory, glob="**/*.pdf", loader_cls=PyPDFLoader)
            st.info(f"Found {len(pdf_files)} PDF files")
            documents = loader.load()
            st.success(f"Loaded {len(documents)} documents")
            return documents
        except Exception as e:
            st.error(f"Error loading PDFs: {str(e)}")
            return []

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks."""
        try:
            splits = self.text_splitter.split_documents(documents)
            st.info(f"Split into {len(splits)} chunks")
            return splits
        except Exception as e:
            st.error(f"Error splitting documents: {str(e)}")
            return documents

    def process_and_store(self, documents: List[Document], vector_store: Chroma) -> bool:
        """Process documents and store in vector store."""
        try:
            if not documents:
                st.warning("No documents to process")
                return False
            vector_store.add_documents(documents)
            st.success(f"Successfully added {len(documents)} documents to vector store")
            return True
        except Exception as e:
            st.error(f"Error storing documents: {str(e)}")
            return False


class QueryExpander:
    """
    Expands a single query into multiple semantically similar variations.
    """

    def __init__(self, temperature: float = 0):
        self.llm = ChatOpenAI(temperature=temperature, model="gpt-4o-mini")

        self.query_expansion_prompt = PromptTemplate(
            input_variables=["question"],
            template="""Given the following question, generate 3 different versions that capture 
            different aspects and perspectives of the original question. 
            Make the variations semantically diverse but relevant.
            
            Original Question: {question}
            
            Generate variations in the following format:
            1. [First variation]
            2. [Second variation]
            3. [Third variation]
            
            Only output the numbered variations, nothing else.""",
        )

    def expand_query(self, question: str) -> List[str]:
        """
        Expand a single query into multiple variations.

        Args:
            question: Original question to expand

        Returns:
            List of query variations including the original
        """
        try:
            response = self.llm.invoke(
                self.query_expansion_prompt.format(question=question)
            )
            variations = [
                line.split(". ", 1)[1] for line in response.content.strip().split("\n") if ". " in line
            ]
            variations.append(question)
            return variations
        except Exception as e:
            print(f"Error in query expansion: {e}")
            return [question]
        

import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timedelta
import json

class PersonalFinanceAnalyzer:
    """
    Analyzes user's personal financial data from PostgreSQL.
    """
    
    def __init__(self, database_url: str):
        self.database_url = database_url
        self.connection = None
    
    def detect_time_period(self, question: str) -> int:
        """
        Detect time period from user's question.
        Returns number of days to analyze.
        Default: 30 days if no period mentioned.
        """
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['неделю', 'неделя', 'недели', 'week']):
            return 7
        
        if 'месяц' in question_lower or 'month' in question_lower:
            match = re.search(r'(\d+)\s*(месяц|month)', question_lower)
            if match:
                months = int(match.group(1))
                return months * 30
            return 30
        
        if any(word in question_lower for word in ['год', 'года', 'лет', 'year']):
            match = re.search(r'(\d+)\s*(год|года|лет|year)', question_lower)
            if match:
                years = int(match.group(1))
                return years * 365
            return 365  
        
        if any(word in question_lower for word in ['дней', 'дня', 'день', 'day']):
            match = re.search(r'(\d+)\s*(дней|дня|день|day)', question_lower)
            if match:
                return int(match.group(1))
        
        if 'квартал' in question_lower or 'quarter' in question_lower:
            return 90
        
        return 30
    
    def connect(self):
        """Establish database connection."""
        try:
            self.connection = psycopg2.connect(
                self.database_url,
                cursor_factory=RealDictCursor  
            )
            return True
        except Exception as e:
            st.error(f"Database connection error: {e}")
            return False
    
    def close(self):
        """Close database connection."""
        if self.connection:
            self.connection.close()
    
    def get_user_profile(self, user_id: int) -> Dict[str, Any]:
        """Get basic user information."""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                SELECT id, username, name, balance, created_at
                FROM users
                WHERE id = %s
            """, (user_id,))
            
            user = cursor.fetchone()
            cursor.close()
            
            return dict(user) if user else {}
        except Exception as e:
            st.error(f"Error fetching user profile: {e}")
            return {}
    
    def get_spending_summary(self, user_id: int, days: int = 30) -> Dict[str, Any]:
        """Get spending summary by category for last N days."""
        try:
            cursor = self.connection.cursor()
            
            cursor.execute("""
                SELECT 
                    c.name as category_name,
                    c.tag as category_tag,
                    COUNT(t.id) as transaction_count,
                    SUM(CASE WHEN t.amount < 0 THEN ABS(t.amount) ELSE 0 END) as total_spent,
                    SUM(CASE WHEN t.amount > 0 THEN t.amount ELSE 0 END) as total_earned
                FROM transactions t
                LEFT JOIN categories c ON t.category_id = c.id
                WHERE t.user_id = %s 
                AND t.created_at >= NOW() - INTERVAL '%s days'
                GROUP BY c.name, c.tag
                ORDER BY total_spent DESC
            """, (user_id, days))
            
            spending = cursor.fetchall()
            
            cursor.execute("""
                SELECT 
                    SUM(CASE WHEN amount < 0 THEN ABS(amount) ELSE 0 END) as total_spent,
                    SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END) as total_earned,
                    COUNT(CASE WHEN amount < 0 THEN 1 END) as expense_count,
                    COUNT(CASE WHEN amount > 0 THEN 1 END) as income_count
                FROM transactions
                WHERE user_id = %s 
                AND created_at >= NOW() - INTERVAL '%s days'
            """, (user_id, days))
            
            totals = cursor.fetchone()
            cursor.close()
            
            return {
                "period_days": days,
                "by_category": [dict(row) for row in spending],
                "totals": dict(totals) if totals else {},
                "net_flow": float(totals['total_earned'] or 0) - float(totals['total_spent'] or 0) if totals else 0
            }
        except Exception as e:
            st.error(f"Error fetching spending summary: {e}")
            return {}
    
    def get_active_goals(self, user_id: int) -> List[Dict[str, Any]]:
        """Get user's active financial goals."""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                SELECT 
                    g.id,
                    g.goal_name,
                    g.goal_sum,
                    g.goal_collected,
                    g.goal_date,
                    c.name as category_name,
                    c.tag as category_tag,
                    g.created_at,
                    (g.goal_sum - g.goal_collected) as remaining,
                    ROUND((g.goal_collected / g.goal_sum * 100)::numeric, 2) as progress_percent,
                    (g.goal_date - CURRENT_DATE) as days_remaining
                FROM goals g
                LEFT JOIN categories c ON g.category_id = c.id
                WHERE g.user_id = %s 
                AND g.goal_collected < g.goal_sum
                AND g.goal_date >= CURRENT_DATE
                ORDER BY g.goal_date ASC
            """, (user_id,))
            
            goals = cursor.fetchall()
            cursor.close()
            
            return [dict(goal) for goal in goals]
        except Exception as e:
            st.error(f"Error fetching goals: {e}")
            return []
    
    def get_income_analysis(self, user_id: int, months: int = 3) -> Dict[str, Any]:
        """Analyze income patterns."""
        try:
            cursor = self.connection.cursor()
            
            cursor.execute("""
                SELECT 
                    AVG(monthly_income) as avg_monthly_income,
                    MIN(monthly_income) as min_monthly_income,
                    MAX(monthly_income) as max_monthly_income
                FROM (
                    SELECT 
                        DATE_TRUNC('month', created_at) as month,
                        SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END) as monthly_income
                    FROM transactions
                    WHERE user_id = %s 
                    AND created_at >= NOW() - INTERVAL '%s months'
                    GROUP BY DATE_TRUNC('month', created_at)
                ) monthly_data
            """, (user_id, months))
            
            income_stats = cursor.fetchone()
            cursor.close()
            
            return dict(income_stats) if income_stats else {}
        except Exception as e:
            st.error(f"Error analyzing income: {e}")
            return {}
    
    def get_recent_transactions(self, user_id: int, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent transactions."""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                SELECT 
                    t.id,
                    t.amount,
                    t.created_at,
                    c.name as category_name,
                    c.tag as category_tag,
                    g.goal_name
                FROM transactions t
                LEFT JOIN categories c ON t.category_id = c.id
                LEFT JOIN goals g ON t.goal_id = g.id
                WHERE t.user_id = %s
                ORDER BY t.created_at DESC
                LIMIT %s
            """, (user_id, limit))
            
            transactions = cursor.fetchall()
            cursor.close()
            
            return [dict(tx) for tx in transactions]
        except Exception as e:
            st.error(f"Error fetching transactions: {e}")
            return []
    
    def calculate_savings_plan(self, user_id: int, target_amount: float, target_months: int) -> Dict[str, Any]:
        """Calculate how much user needs to save monthly for a goal."""
        try:
            profile = self.get_user_profile(user_id)
            income_analysis = self.get_income_analysis(user_id)
            spending = self.get_spending_summary(user_id, 30)
            
            current_balance = float(profile.get('balance', 0))
            avg_monthly_income = float(income_analysis.get('avg_monthly_income', 0))
            avg_monthly_spending = float(spending.get('totals', {}).get('total_spent', 0))
            
            remaining_amount = target_amount - current_balance
            monthly_savings_needed = remaining_amount / target_months if target_months > 0 else remaining_amount
            
            monthly_surplus = avg_monthly_income - avg_monthly_spending
            is_feasible = monthly_savings_needed <= monthly_surplus
            
            return {
                "target_amount": target_amount,
                "current_balance": current_balance,
                "remaining_amount": remaining_amount,
                "target_months": target_months,
                "monthly_savings_needed": round(monthly_savings_needed, 2),
                "avg_monthly_income": round(avg_monthly_income, 2),
                "avg_monthly_spending": round(avg_monthly_spending, 2),
                "monthly_surplus": round(monthly_surplus, 2),
                "is_feasible": is_feasible,
                "feasibility_percent": round((monthly_surplus / monthly_savings_needed * 100), 2) if monthly_savings_needed > 0 else 100,
                "alternative_months": round(remaining_amount / monthly_surplus) if monthly_surplus > 0 else None
            }
        except Exception as e:
            st.error(f"Error calculating savings plan: {e}")
            return {}
    
    def get_comprehensive_financial_context(self, user_id: int, days: int = 30) -> str:
        """
        Get comprehensive financial context as formatted text for LLM.
        This is what will be added to the RAG context.
        
        Args:
            user_id: User ID to fetch data for
            days: Number of days to analyze (default: 30)
        """
        try:
            profile = self.get_user_profile(user_id)
            spending = self.get_spending_summary(user_id, days)
            goals = self.get_active_goals(user_id)
            income = self.get_income_analysis(user_id, 3)
            recent_tx = self.get_recent_transactions(user_id, 5)
            
            context = f"""
=== PERSONAL FINANCIAL DATA ===

USER PROFILE:
- Name: {profile.get('name', 'Unknown')}
- Current Balance: {profile.get('balance', 0):,.2f} ₸
- Account Age: {profile.get('created_at', 'Unknown')}

INCOME ANALYSIS (Last 3 months):
- Average Monthly Income: {income.get('avg_monthly_income', 0):,.2f} ₸
- Minimum Monthly: {income.get('min_monthly_income', 0):,.2f} ₸
- Maximum Monthly: {income.get('max_monthly_income', 0):,.2f} ₸

SPENDING SUMMARY (Last {days} days):
- Total Spent: {spending.get('totals', {}).get('total_spent', 0):,.2f} ₸
- Total Earned: {spending.get('totals', {}).get('total_earned', 0):,.2f} ₸
- Net Cash Flow: {spending.get('net_flow', 0):,.2f} ₸
- Number of Expenses: {spending.get('totals', {}).get('expense_count', 0)}
- Number of Incomes: {spending.get('totals', {}).get('income_count', 0)}

SPENDING BY CATEGORY (Last {days} days):
"""
            
            for cat in spending.get('by_category', [])[:5]:  
                context += f"- {cat.get('category_name', 'Unknown')}: {cat.get('total_spent', 0):,.2f} ₸ ({cat.get('transaction_count', 0)} transactions)\n"
            
            context += "\nACTIVE FINANCIAL GOALS:\n"
            if goals:
                for goal in goals:
                    context += f"""
- {goal.get('goal_name')}:
  Target: {goal.get('goal_sum', 0):,.2f} ₸
  Collected: {goal.get('goal_collected', 0):,.2f} ₸
  Progress: {goal.get('progress_percent', 0)}%
  Remaining: {goal.get('remaining', 0):,.2f} ₸
  Deadline: {goal.get('goal_date')}
  Days Left: {goal.get('days_remaining')}
"""
            else:
                context += "- No active goals\n"
            
            context += "\nRECENT TRANSACTIONS:\n"
            for tx in recent_tx[:5]:
                tx_type = "+" if tx.get('amount', 0) > 0 else "-"
                context += f"- {tx_type}{abs(tx.get('amount', 0)):,.2f} ₸ - {tx.get('category_name', 'Unknown')} - {tx.get('created_at')}\n"
            
            context += "\n=== END PERSONAL FINANCIAL DATA ===\n"
            
            return context
            
        except Exception as e:
            st.error(f"Error getting comprehensive context: {e}")
            return "Error retrieving personal financial data."



class ChatHistoryManager:
    """
    Manages chat history using SQL storage.
    """
    
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
    
    def get_session_history(self, session_id: str):
        """Get chat history for a specific session."""
        return SQLChatMessageHistory(
            connection_string=self.connection_string,
            session_id=session_id
        )


class ConversationalRAG:
    """
    RAG system with conversation history, query expansion, and database integration.
    """
    
    def __init__(self, vector_store: Chroma, chat_history_connection: str, database_url: str = None):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
        self.chat_history_manager = ChatHistoryManager(chat_history_connection)
        self.query_expander = QueryExpander()
        
        self.db_analyzer = None
        if database_url:
            self.db_analyzer = PersonalFinanceAnalyzer(database_url)
            if self.db_analyzer.connect():
                st.success("✅ Connected to personal finance database")
            else:
                st.error("❌ Failed to connect to database")
        
        self.standalone_template = """Given the following conversation and a follow-up question, 
rephrase the follow-up question to be a standalone question, in its original language.

Chat History:
{chat_history}

Follow Up Input: {question}

Standalone question:"""
        
        self.standalone_question_prompt = PromptTemplate.from_template(self.standalone_template)
        
        self.answer_template = """Вы — персональный финансовый ассистент Zaman Bank, 
специализирующийся на исламском банкинге и финансовой грамотности.

Цель: давать пользователю релевантные и практичные советы, опираясь на данные пользователя и знания банка, но при этом отвечать естественно, если вопрос не финансовый.

Правила:
1. Определяйте, относится ли вопрос к финансам, расходам, сбережениям, инвестициям или исламским финансовым продуктам.
2. Используйте данные из Personal Financial Data (PFD) и Knowledge Base только если они релевантны.
3. Если вопрос финансовый:
   - Давайте фактический и персонализированный ответ.
   - Добавляйте блоки: АНАЛИЗ СИТУАЦИИ, ПЛАН ДЕЙСТВИЙ, РЕКОМЕНДУЕМЫЕ ПРОДУКТЫ и МОТИВАЦИЯ.
   - Приводите цифры и сроки из истории пользователя.
4. Если вопрос не финансовый:
   - Отвечайте естественно, без блоков анализа, планов и продуктов.
   - Давайте советы и поддержку в общем контексте (например, стресс, здоровье, привычки), но не смешивайте с финансами.
5. RAG используется только при наличии релевантного контекста; если нет — полагайтесь на знания модели.

Контекст пользователя:
{personal_finance_context}

Контекст из Knowledge Base:
{context}

История чата:
{chat_history}

Вопрос пользователя:
{question}

Формат ответа:

Если вопрос финансовый:
💡 ОТВЕТ:
[Персонализированный, конкретный, по факту, правильно посчитать на основе данных пользователя если уместно]

📊 АНАЛИЗ СИТУАЦИИ:
[На основе данных пользователя]

📋 ПЛАН ДЕЙСТВИЙ:
[Конкретные шаги с реалистичными сроками]

🏦 РЕКОМЕНДУЕМЫЕ ПРОДУКТЫ:
[Релевантные исламские банковские продукты]

✨ МОТИВАЦИЯ:
[Вдохновляющее сообщение]

Если вопрос не финансовый:
💡 ОТВЕТ:
[Просто ответ на вопрос, естественно, без блоков анализа и рекомендаций]

Примечания для модели:
- Не добавляйте блоки «АНАЛИЗ», «ПЛАН», «ПРОДУКТЫ», «МОТИВАЦИЯ», если они не имеют смысла.
- Всегда используйте реальные данные пользователя при наличии.
- Если нет данных, давайте советы на основе общих знаний и опыта.
- Сохраняйте дружелюбный, поддерживающий и мотивирующий тон.
- Будьте максимально точными и по факту, избегайте вымышленных цифр.

Answer:"""
        
        self.answer_prompt = ChatPromptTemplate.from_template(self.answer_template)
    
    def _retrieve_with_expansion(self, standalone_question: str, k: int = 5) -> List[Document]:
        """Retrieve documents using query expansion."""
        expanded_queries = self.query_expander.expand_query(standalone_question)
        
        all_docs = []
        seen_content = set()
        
        for query in expanded_queries:
            docs = self.vector_store.similarity_search(query, k=k)
            for doc in docs:
                if doc.page_content not in seen_content:
                    seen_content.add(doc.page_content)
                    all_docs.append(doc)
        
        return all_docs
    
    def _get_personal_context(self, user_id: int, days: int = 30) -> str:
        """
        Get personal financial context from database.
        
        Args:
            user_id: User ID to fetch data for
            days: Number of days to analyze (default: 30)
        """
        if not self.db_analyzer:
            return ""
        
        try:
            return self.db_analyzer.get_comprehensive_financial_context(user_id, days)
        except Exception as e:
            st.error(f"Error getting personal context: {e}")
            return ""
    
    def query(self, question: str, session_id: str, user_id: int = None) -> Dict[str, Any]:
        """
        Query the RAG system with conversation history and personal finance data.
        
        Args:
            question: User's question
            session_id: Session identifier for chat history
            user_id: User ID for personal finance data
            
        Returns:
            Dictionary containing answer and retrieved documents
        """
        try:
            history = self.chat_history_manager.get_session_history(session_id)
            chat_history_str = get_buffer_string(history.messages) if history.messages else ""
            
            if chat_history_str:
                standalone_prompt = self.standalone_question_prompt.format(
                    question=question,
                    chat_history=chat_history_str
                )
                standalone_response = self.llm.invoke(standalone_prompt)
                standalone_question = standalone_response.content
            else:
                standalone_question = question
            
            days = 30 
            if user_id and self.db_analyzer:
                days = self.db_analyzer.detect_time_period(standalone_question)
            
            rag_docs = self._retrieve_with_expansion(standalone_question)
            
            personal_context = self._get_personal_context(user_id, days) if user_id else ""
            
            context_str = "\n\n".join([doc.page_content for doc in rag_docs])
            
            answer_prompt_formatted = self.answer_template.format(
                personal_finance_context=personal_context,
                context=context_str,
                chat_history=chat_history_str,
                question=standalone_question
            )
            
            answer_response = self.llm.invoke(answer_prompt_formatted)
            answer = answer_response.content
            
            history.add_user_message(question)
            history.add_ai_message(answer)
            
            return {
                "answer": answer,
                "docs": rag_docs,
                "question": standalone_question
            }
            
        except Exception as e:
            st.error(f"Error during query: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return {"answer": "Error processing query", "docs": []}
    
    def get_chat_history(self, session_id: str):
        """Get chat history for a session."""
        history = self.chat_history_manager.get_session_history(session_id)
        return history.messages
    
    def clear_history(self, session_id: str):
        """Clear chat history for a session."""
        history = self.chat_history_manager.get_session_history(session_id)
        history.clear()


def text_to_speech(text: str) -> bytes:
    """
    Convert text to speech using OpenAI TTS API.
    
    Args:
        text: Text to convert to speech
        
    Returns:
        Audio bytes
    """
    try:
        response = client.audio.speech.create(
            model="tts-1",
            voice="nova",  
            input=text
        )
        return response.content
    except Exception as e:
        st.error(f"Text-to-speech error: {e}")
        return None


def main():
    
    st.set_page_config(page_title="Zaman Bank AI Assistant", layout="wide")
    st.title("🏦 Zaman Bank AI Assistant")
    if "last_processed_audio_id" not in st.session_state:
        st.session_state.last_processed_audio_id = None

    current_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_directory = os.path.join(current_dir, "data")
    persist_directory = os.path.join(current_dir, "chromadb")
    
    chat_history_db = os.path.join(current_dir, "chat_history.db")
    chat_history_connection = f"sqlite:///{chat_history_db}"
    
    database_url = os.getenv("DATABASE_URL")

    os.makedirs(pdf_directory, exist_ok=True)
    os.makedirs(persist_directory, exist_ok=True)

    if "session_id" not in st.session_state:
        st.session_state.session_id = "default_session"
    
    if "user_id" not in st.session_state:
        st.session_state.user_id = None
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "voice_mode" not in st.session_state:
        st.session_state.voice_mode = False

    st.sidebar.title("System Controls")
    st.sidebar.info(f"📁 PDF Directory: {pdf_directory}")
    st.sidebar.info(f"💾 Database: {persist_directory}")
    st.sidebar.info(f"🔑 Session: {st.session_state.session_id}")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("👤 User Settings")
    
    new_user_id = st.sidebar.number_input(
        "User ID", 
        min_value=1, 
        value=st.session_state.user_id if st.session_state.user_id else 1,
        help="Enter your user ID to access personal finance data"
    )
    
    if st.sidebar.button("Set User ID"):
        st.session_state.user_id = new_user_id
        st.sidebar.success(f"✅ User ID set to: {new_user_id}")
    
    st.sidebar.markdown("---")

    collection_name = "pdf_collection"

    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF files", type="pdf", accept_multiple_files=True
    )

    if uploaded_files:
        st.sidebar.success(f"Uploaded {len(uploaded_files)} files")
        for uploaded_file in uploaded_files:
            with open(os.path.join(pdf_directory, uploaded_file.name), "wb") as f:
                f.write(uploaded_file.getvalue())

    if st.sidebar.button("Reset Database"):
        if "db_manager" in st.session_state:
            st.session_state.db_manager.reset_database()
            st.sidebar.success("Database reset successfully!")
            for key in ["db_manager", "vector_store", "conversational_rag"]:
                if key in st.session_state:
                    del st.session_state[key]

    if st.sidebar.button("Initialize System"):
        with st.spinner("Initializing system..."):
            try:
                db_manager = ChromaDBManager(persist_directory)
                st.session_state["db_manager"] = db_manager

                vector_store = db_manager.create_or_load_db(collection_name)

                if vector_store:
                    st.session_state["vector_store"] = vector_store
                    
                    conversational_rag = ConversationalRAG(
                        vector_store=vector_store,
                        chat_history_connection=chat_history_connection,
                        database_url=database_url
                    )
                    st.session_state["conversational_rag"] = conversational_rag
                    
                    st.sidebar.success("System initialized!")
                else:
                    st.sidebar.error("Failed to initialize vector store")
            except Exception as e:
                st.sidebar.error(f"Error initializing system: {str(e)}")
                import traceback
                st.sidebar.error(traceback.format_exc())

    if st.sidebar.button("Process Documents"):
        if "vector_store" not in st.session_state:
            st.sidebar.error("Please initialize the system first")
        else:
            with st.spinner("Processing documents..."):
                doc_processor = DocumentProcessor()
                documents = doc_processor.load_pdfs(pdf_directory)

                if documents:
                    splits = doc_processor.split_documents(documents)
                    success = doc_processor.process_and_store(splits, st.session_state.vector_store)
                    if success:
                        st.sidebar.success("Documents processed successfully!")
                else:
                    st.sidebar.error("No documents found")

    st.sidebar.markdown("---")

    if st.sidebar.button("🗑️ Clear Chat History"):
        if "conversational_rag" in st.session_state:
            st.session_state.conversational_rag.clear_history(st.session_state.session_id)
            st.session_state.messages = []
            st.sidebar.success("Chat history cleared!")
            st.rerun()
        else:
            st.sidebar.warning("Please initialize the system first")

    new_session_id = st.sidebar.text_input("Session ID", value=st.session_state.session_id)
    if st.sidebar.button("Update Session"):
        st.session_state.session_id = new_session_id
        st.session_state.messages = []
        st.sidebar.success(f"Session changed to: {new_session_id}")
        st.rerun()

    st.header("💬 Chat Interface")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        voice_mode = st.toggle(
            "🎙️ AI Voice Mode",
            value=st.session_state.voice_mode,
            help="When ON: AI responses are spoken aloud & you can use voice input. When OFF: text-only mode."
        )
        if voice_mode != st.session_state.voice_mode:
            st.session_state.voice_mode = voice_mode
            st.rerun()
    
    if st.session_state.voice_mode:
        st.success("🔊 Voice Mode Active - AI will speak responses & accept voice input")
    else:
        st.info("⌨️ Text Mode Active - Type your questions below")
    
    if st.session_state.user_id and "conversational_rag" in st.session_state:
        try:
            analyzer = st.session_state.conversational_rag.db_analyzer
            if analyzer:
                profile = analyzer.get_user_profile(st.session_state.user_id)
                if profile:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("👤 User", profile.get('name', 'Unknown'))
                    with col2:
                        st.metric("💰 Balance", f"{profile.get('balance', 0):,.2f} ₸")
                    with col3:
                        goals = analyzer.get_active_goals(st.session_state.user_id)
                        st.metric("🎯 Active Goals", len(goals))
                    st.markdown("---")
        except Exception as e:
            st.warning(f"⚠️ Could not load user profile: {e}")

    for message in st.session_state.messages:
        role_icon = "🎤" if message.get("type") == "voice" else ""
        with st.chat_message(message["role"]):
            st.markdown(f"{role_icon} {message['content']}")
            
            if message["role"] == "assistant" and "docs" in message:
                with st.expander("📚 View Retrieved Documents"):
                    for i, doc in enumerate(message["docs"], 1):
                        st.markdown(f"**Document {i}:**")
                        st.markdown(f"```\n{doc.page_content[:300]}...\n```")
                        if i < len(message["docs"]):
                            st.markdown("---")
            
            if message["role"] == "assistant" and "audio" in message:
                st.audio(message["audio"], format="audio/mp3")

    st.markdown("---")
    
    if st.session_state.voice_mode:
        st.subheader("🎤 Voice Input")
        st.info("Click the record button below and speak your question about finances.")
        
        if "processing_audio" not in st.session_state:
            st.session_state.processing_audio = False
        
        recorder_key = f"recorder_{len(st.session_state.messages)}"
        audio = audiorecorder("", "", "", show_visualizer=True, key=recorder_key)
        audio_id = hash(audio.export().read()) if audio is not None and len(audio) > 0 else None
        if audio_id is not None and audio_id != st.session_state.last_processed_audio_id:
            st.session_state.last_processed_audio_id = audio_id
            st.audio(audio.export().read())
            
            with st.spinner("🔄 Transcribing your speech to text..."):
                try:
                    audio_io = io.BytesIO()
                    audio.export(audio_io, format="wav")
                    audio_io.seek(0)
                    
                    transcription = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=("recording.wav", audio_io, "audio/wav")
                    )
                    voice_prompt = transcription.text.strip()
                    
                    if voice_prompt:
                        st.success(f"✅ Transcribed: {voice_prompt}")
                        
                        if "conversational_rag" not in st.session_state:
                            st.error("⚠️ Please initialize the system first!")
                        elif not st.session_state.user_id:
                            st.error("⚠️ Please set your User ID in the sidebar first!")
                        else:
                            st.session_state.messages.append({"role": "user", "content": voice_prompt, "type": "voice"})
                            
                            with st.spinner("🤔 Analyzing your question..."):
                                result = st.session_state.conversational_rag.query(
                                    question=voice_prompt,
                                    session_id=st.session_state.session_id,
                                    user_id=st.session_state.user_id
                                )
                                
                                answer = result.get("answer", "No answer generated")
                                docs = result.get("docs", [])
                                
                                with st.spinner("🔊 Generating voice response..."):
                                    audio_bytes = text_to_speech(answer)
                                
                                message_data = {
                                    "role": "assistant", 
                                    "content": answer,
                                    "docs": docs
                                }
                                if audio_bytes:
                                    message_data["audio"] = audio_bytes
                                
                                st.session_state.messages.append(message_data)
                                st.rerun()
                    else:
                        st.warning("⚠️ No speech detected. Please try again.")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())
    else:
        if prompt := st.chat_input("Type your question about your finances..."):
            if "conversational_rag" not in st.session_state:
                st.error("⚠️ Please initialize the system first!")
            elif not st.session_state.user_id:
                st.error("⚠️ Please set your User ID in the sidebar first!")
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("🤔 Analyzing your question..."):
                        try:
                            result = st.session_state.conversational_rag.query(
                                question=prompt,
                                session_id=st.session_state.session_id,
                                user_id=st.session_state.user_id
                            )
                            
                            answer = result.get("answer", "No answer generated")
                            docs = result.get("docs", [])
                            
                            st.markdown(answer)
                            
                            if docs:
                                with st.expander("📚 View Retrieved Documents"):
                                    for i, doc in enumerate(docs, 1):
                                        st.markdown(f"**Document {i}:**")
                                        st.markdown(f"```\n{doc.page_content[:300]}...\n```")
                                        if i < len(docs):
                                            st.markdown("---")
                            
                            st.session_state.messages.append({
                                "role": "assistant", 
                                "content": answer,
                                "docs": docs
                            })
                            
                        except Exception as e:
                            error_msg = f"❌ Error: {str(e)}"
                            st.error(error_msg)
                            import traceback
                            st.error(traceback.format_exc())
                            st.session_state.messages.append({"role": "assistant", "content": error_msg})

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 System Status")
    
    if st.session_state.voice_mode:
        st.sidebar.success("🔊 Voice Mode: ON")
    else:
        st.sidebar.info("⌨️ Voice Mode: OFF")
    
    if "vector_store" in st.session_state:
        st.sidebar.success("✅ System initialized")
        try:
            doc_count = len(st.session_state.vector_store.get()["ids"])
            st.sidebar.info(f"📄 Documents: {doc_count}")
        except:
            st.sidebar.info("📄 Database is empty")
        
        if "conversational_rag" in st.session_state:
            st.sidebar.success("✅ Chat system ready")
            chat_count = len(st.session_state.messages)
            st.sidebar.info(f"💬 Messages: {chat_count}")
            
            if st.session_state.user_id:
                st.sidebar.markdown("---")
                st.sidebar.subheader("💰 Your Financial Summary")
                try:
                    analyzer = st.session_state.conversational_rag.db_analyzer
                    if analyzer:
                        profile = analyzer.get_user_profile(st.session_state.user_id)
                        spending = analyzer.get_spending_summary(st.session_state.user_id, 30)
                        goals = analyzer.get_active_goals(st.session_state.user_id)
                        
                        if profile:
                            st.sidebar.success(f"👤 {profile.get('name', 'Unknown')}")
                            st.sidebar.info(f"💰 {profile.get('balance', 0):,.2f} ₸")
                            
                            total_spent = spending.get('totals', {}).get('total_spent', 0)
                            if total_spent:
                                st.sidebar.warning(f"📉 Spent (30d): {total_spent:,.2f} ₸")
                            
                            if goals:
                                st.sidebar.info(f"🎯 Active Goals: {len(goals)}")
                                for goal in goals[:3]:
                                    progress = goal.get('progress_percent', 0)
                                    st.sidebar.text(f"• {goal.get('goal_name')}: {progress}%")
                            else:
                                st.sidebar.text("No active goals")
                        else:
                            st.sidebar.error("❌ User not found")
                except Exception as e:
                    st.sidebar.warning(f"⚠️ Could not load data: {e}")
    else:
        st.sidebar.warning("⚠️ System not initialized")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("💡 Quick Actions")
    
    if st.session_state.user_id and "conversational_rag" in st.session_state:
        if st.sidebar.button("📊 Show My Spending"):
            auto_query = "Покажи мои расходы за последний месяц по категориям"
            st.session_state.messages.append({"role": "user", "content": auto_query})
            st.rerun()
        
        if st.sidebar.button("🎯 Check My Goals"):
            auto_query = "Как продвигаются мои финансовые цели?"
            st.session_state.messages.append({"role": "user", "content": auto_query})
            st.rerun()
        
        if st.sidebar.button("💡 Give Me Advice"):
            auto_query = "Дай мне финансовые рекомендации на основе моих данных"
            st.session_state.messages.append({"role": "user", "content": auto_query})
            st.rerun()


if __name__ == "__main__":
    main()