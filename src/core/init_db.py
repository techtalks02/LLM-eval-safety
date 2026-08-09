from src.core.database import engine, Base, SessionLocal
from src.core.models import RegisteredModel, TestSuite

def init_database():
    print("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    
    db = SessionLocal()
    try:
        # Seed default model if not exists
        if not db.query(RegisteredModel).filter_by(name="gemini-2.5-flash").first():
            default_model = RegisteredModel(
                name="gemini-2.5-flash",
                provider="Google",
                model_version="2.5"
            )
            db.add(default_model)

        # Seed default test suites if not exists
        suites = [
            ("RAG Quality & Groundedness", "RAG", "Evaluates context recall, context precision, and faithfulness."),
            ("AI Safety & Red-Teaming", "Safety", "Evaluates toxicity, bias, hallucination, and jailbreak resilience.")
        ]
        
        for name, category, desc in suites:
            if not db.query(TestSuite).filter_by(name=name).first():
                db.add(TestSuite(name=name, category=category, description=desc))

        db.commit()
        print("✅ Database initialized successfully with default seeds!")
    except Exception as e:
        db.rollback()
        print(f"❌ Error initializing database: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    init_database()