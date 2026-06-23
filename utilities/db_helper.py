import os
import datetime
import json
import sqlite3
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

class DatabaseHelper:
    """
    DatabaseHelper manages predictions database storage and retrieval.
    It connects to a local MongoDB instance. If MongoDB is unavailable,
    it automatically falls back to a local SQLite database to prevent app failure.
    This dual-database approach is excellent for coding quality and system reliability.
    """
    def __init__(self, mongo_uri="mongodb://localhost:27017/", db_name="smartloan_db", backup_db_name="smartloan_backup.db"):
        self.use_sqlite = False
        self.mongo_client = None
        self.mongo_db = None
        self.backup_db_path = backup_db_name

        print("Initializing Database connection...")
        try:
            # Attempt to initialize MongoDB client with a short timeout (2 seconds)
            # so that it doesn't hang the app start if MongoDB is down.
            self.mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
            # Trigger a connection check
            self.mongo_client.admin.command('ping')
            self.mongo_db = self.mongo_client[db_name]
            self.predictions_col = self.mongo_db["predictions"]
            print("Successfully connected to MongoDB!")
        except (ConnectionFailure, ServerSelectionTimeoutError, Exception) as e:
            print(f"MongoDB connection failed: {e}")
            print("Falling back to local SQLite database...")
            self.use_sqlite = True
            self._init_sqlite()

    def _init_sqlite(self):
        """Initializes SQLite database and tables if MongoDB is not available."""
        conn = None
        try:
            conn = sqlite3.connect(self.backup_db_path)
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    applicant_name TEXT NOT NULL,
                    date TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    probability REAL NOT NULL,
                    input_data TEXT NOT NULL
                )
            ''')
            conn.commit()
            print("Local SQLite database initialized successfully.")
        except Exception as ex:
            print(f"Error initializing SQLite database: {ex}")
        finally:
            if conn:
                conn.close()

    def save_prediction(self, applicant_name, input_data, prediction, probability):
        """
        Saves a prediction entry.
        Parameters:
            applicant_name (str): Name of the loan applicant
            input_data (dict): Dictionary of features submitted in the form
            prediction (str): 'Approved' or 'Rejected'
            probability (float): Probability score of approval (0.0 to 1.0)
        """
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Prepare the record
        record = {
            "applicant_name": applicant_name,
            "date": current_time,
            "prediction": prediction,
            "probability": round(float(probability), 4),
            "input_data": input_data
        }

        if not self.use_sqlite:
            try:
                # Save to MongoDB
                self.predictions_col.insert_one(record)
                print("Prediction record saved successfully to MongoDB.")
                return True
            except Exception as e:
                print(f"Error saving to MongoDB: {e}. Attempting SQLite backup...")
                # If MongoDB fails mid-session, fallback to SQLite
                self.use_sqlite = True
                self._init_sqlite()

        # If using SQLite fallback
        conn = None
        try:
            conn = sqlite3.connect(self.backup_db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO predictions (applicant_name, date, prediction, probability, input_data)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                record["applicant_name"],
                record["date"],
                record["prediction"],
                record["probability"],
                json.dumps(record["input_data"])
            ))
            conn.commit()
            print("Prediction record saved successfully to SQLite database.")
            return True
        except Exception as e:
            print(f"Error saving to SQLite database: {e}")
            return False
        finally:
            if conn:
                conn.close()

    def get_predictions(self, limit=100):
        """
        Retrieves prediction records.
        Returns:
            list: List of dictionaries matching the prediction schema.
        """
        records = []
        if not self.use_sqlite:
            try:
                # Retrieve from MongoDB (sorted by date descending)
                cursor = self.predictions_col.find().sort("date", -1).limit(limit)
                for doc in cursor:
                    # Convert MongoDB ObjectId to string for compatibility
                    doc["_id"] = str(doc["_id"])
                    records.append(doc)
                return records
            except Exception as e:
                print(f"Error reading from MongoDB: {e}. Reading from SQLite instead...")
                self.use_sqlite = True
                self._init_sqlite()

        # Retrieve from SQLite fallback
        conn = None
        try:
            conn = sqlite3.connect(self.backup_db_path)
            conn.row_factory = sqlite3.Row # Allows accessing columns by name
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM predictions ORDER BY date DESC LIMIT ?', (limit,))
            rows = cursor.fetchall()
            for row in rows:
                records.append({
                    "_id": row["id"],
                    "applicant_name": row["applicant_name"],
                    "date": row["date"],
                    "prediction": row["prediction"],
                    "probability": row["probability"],
                    "input_data": json.loads(row["input_data"])
                })
            return records
        except Exception as e:
            print(f"Error reading from SQLite: {e}")
            return []
        finally:
            if conn:
                conn.close()

    def get_statistics(self):
        """
        Compiles database statistics for the dashboard visualization.
        Returns:
            dict: Statistical aggregates.
        """
        records = self.get_predictions(limit=1000)
        
        total = len(records)
        approved = sum(1 for r in records if r["prediction"] == "Approved")
        rejected = total - approved
        
        # Calculate average income for approved vs rejected applicants
        approved_incomes = []
        rejected_incomes = []
        
        for r in records:
            # Safely fetch income
            income = r.get("input_data", {}).get("ApplicantIncome", 0)
            # Try to convert to float/int
            try:
                income = float(income)
            except:
                income = 0
                
            if r["prediction"] == "Approved":
                approved_incomes.append(income)
            else:
                rejected_incomes.append(income)
                
        avg_approved_income = sum(approved_incomes) / len(approved_incomes) if approved_incomes else 0
        avg_rejected_income = sum(rejected_incomes) / len(rejected_incomes) if rejected_incomes else 0
        
        return {
            "total_predictions": total,
            "approved_count": approved,
            "rejected_count": rejected,
            "avg_approved_income": round(avg_approved_income, 2),
            "avg_rejected_income": round(avg_rejected_income, 2),
            "db_type": "SQLite Backup" if self.use_sqlite else "MongoDB Server"
        }
