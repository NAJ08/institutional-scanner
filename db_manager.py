"""
Database Manager for Institutional Scanner
Handles persistence of scanner results, positions, and P&L tracking
"""

import sqlite3
from datetime import datetime
from typing import List, Dict, Optional
import pandas as pd


class DatabaseManager:
    def __init__(self, db_path: str = "scanner_data.db"):
        """Initialize database connection and create tables if needed"""
        self.db_path = db_path
        self.init_database()
    
    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    def init_database(self):
        """Create tables if they don't exist"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Table 1: Scanner Results (with new risk-adjusted columns)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS scanner_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                company TEXT,
                industry TEXT,
                price REAL,
                rsi REAL,
                rs_105 REAL,
                rs_55 REAL,
                rs_sector REAL,
                sector_vs_nifty REAL,
                inst_hold_pct REAL,
                score INTEGER,
                tags TEXT,
                sharpe REAL,
                sortino REAL,
                gms REAL,
                final_score REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(scan_date, ticker)
            )
        """)
        
        # Migration: Add new columns if they don't exist (for existing databases)
        new_columns = [
            ('sharpe', 'REAL'),
            ('sortino', 'REAL'),
            ('gms', 'REAL'),
            ('final_score', 'REAL')
        ]
        
        for col_name, col_type in new_columns:
            try:
                cursor.execute(f"ALTER TABLE scanner_results ADD COLUMN {col_name} {col_type}")
            except sqlite3.OperationalError:
                # Column already exists
                pass
        
        # Create index for faster date queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_scan_date 
            ON scanner_results(scan_date)
        """)
        
        # Table 2: Positions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                company TEXT,
                entry_date TEXT NOT NULL,
                entry_price REAL NOT NULL,
                quantity INTEGER NOT NULL,
                status TEXT DEFAULT 'Open',
                exit_date TEXT,
                exit_price REAL,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Table 3: Daily P&L Snapshots
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_pnl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_date TEXT NOT NULL UNIQUE,
                total_portfolio_value REAL,
                unrealized_pnl REAL,
                realized_pnl REAL,
                daily_change_pct REAL,
                num_positions INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_snapshot_date 
            ON daily_pnl(snapshot_date)
        """)
        
        conn.commit()
        conn.close()
    
    # ==================== SCANNER RESULTS ====================
    
    def save_scanner_results(self, results_df: pd.DataFrame, scan_date: str = None) -> int:
        """
        Save scanner results to database
        
        Args:
            results_df: DataFrame with scanner results
            scan_date: Date of scan (YYYY-MM-DD), defaults to today
        
        Returns:
            Number of rows inserted
        """
        if scan_date is None:
            scan_date = datetime.now().strftime('%Y-%m-%d')
        
        conn = self.get_connection()
        rows_inserted = 0
        
        for _, row in results_df.iterrows():
            try:
                # Helper to safely get value, handling 'N/A' strings
                def safe_get(col_name, default=None):
                    val = row.get(col_name, default)
                    if val == 'N/A' or pd.isna(val):
                        return None
                    return val
                
                conn.execute("""
                    INSERT OR REPLACE INTO scanner_results 
                    (scan_date, ticker, company, industry, price, rsi, rs_105, rs_55, 
                     rs_sector, sector_vs_nifty, inst_hold_pct, score, tags,
                     sharpe, sortino, gms, final_score)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    scan_date,
                    row['Ticker'],
                    row['Company'],
                    row.get('Industry', ''),
                    row['Price'],
                    row['RSI'],
                    safe_get('RS(105)'),
                    safe_get('RS(55)'),
                    safe_get('RS(Sector)'),
                    safe_get('Sector_vs_Nifty'),
                    row['Inst_Hold_%'],
                    row['Score'],
                    row['Tags'],
                    safe_get('Sharpe'),
                    safe_get('Sortino'),
                    safe_get('GMS'),
                    safe_get('Final_Score')
                ))
                rows_inserted += 1
            except Exception as e:
                print(f"Error inserting {row['Ticker']}: {e}")
                continue
        
        conn.commit()
        conn.close()
        return rows_inserted
    
    def get_scanner_history(self, start_date: str = None, end_date: str = None, 
                           ticker: str = None) -> pd.DataFrame:
        """
        Retrieve historical scanner results
        
        Args:
            start_date: Start date (YYYY-MM-DD), None for all
            end_date: End date (YYYY-MM-DD), None for all
            ticker: Filter by specific ticker, None for all
        
        Returns:
            DataFrame with historical results
        """
        conn = self.get_connection()
        
        query = "SELECT * FROM scanner_results WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND scan_date >= ?"
            params.append(start_date)
        
        if end_date:
            query += " AND scan_date <= ?"
            params.append(end_date)
        
        if ticker:
            query += " AND ticker = ?"
            params.append(ticker)
        
        query += " ORDER BY scan_date DESC, score DESC"
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        return df
    
    def get_scan_dates(self) -> List[str]:
        """Get list of all unique scan dates"""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT scan_date FROM scanner_results ORDER BY scan_date DESC")
        dates = [row[0] for row in cursor.fetchall()]
        conn.close()
        return dates
    
    def get_top_stocks(self, limit: int = 20) -> pd.DataFrame:
        """Get stocks that appeared most frequently in scanner results"""
        conn = self.get_connection()
        query = """
            SELECT ticker, company, COUNT(*) as appearances, 
                   AVG(score) as avg_score, MAX(scan_date) as last_seen
            FROM scanner_results
            GROUP BY ticker
            ORDER BY appearances DESC, avg_score DESC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(limit,))
        conn.close()
        return df
    
    # ==================== POSITIONS ====================
    
    def add_position(self, ticker: str, company: str, entry_date: str, 
                    entry_price: float, quantity: int, notes: str = "") -> int:
        """
        Add a new position
        
        Returns:
            Position ID
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO positions 
            (ticker, company, entry_date, entry_price, quantity, notes, status)
            VALUES (?, ?, ?, ?, ?, ?, 'Open')
        """, (ticker, company, entry_date, entry_price, quantity, notes))
        
        position_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return position_id
    
    def close_position(self, position_id: int, exit_date: str, exit_price: float) -> bool:
        """
        Close a position
        
        Returns:
            True if successful
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE positions 
            SET status = 'Closed', exit_date = ?, exit_price = ?, 
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (exit_date, exit_price, position_id))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return success
    
    def get_open_positions(self) -> pd.DataFrame:
        """Get all open positions"""
        conn = self.get_connection()
        df = pd.read_sql_query(
            "SELECT * FROM positions WHERE status = 'Open' ORDER BY entry_date DESC",
            conn
        )
        conn.close()
        return df
    
    def get_closed_positions(self, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """Get closed positions within date range"""
        conn = self.get_connection()
        
        query = "SELECT * FROM positions WHERE status = 'Closed'"
        params = []
        
        if start_date:
            query += " AND exit_date >= ?"
            params.append(start_date)
        
        if end_date:
            query += " AND exit_date <= ?"
            params.append(end_date)
        
        query += " ORDER BY exit_date DESC"
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    
    def get_position_by_id(self, position_id: int) -> Optional[Dict]:
        """Get specific position by ID"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM positions WHERE id = ?", (position_id,))
        row = cursor.fetchone()
        
        if row:
            columns = [desc[0] for desc in cursor.description]
            result = dict(zip(columns, row))
        else:
            result = None
        
        conn.close()
        return result
    
    # ==================== DAILY P&L ====================
    
    def save_daily_pnl_snapshot(self, snapshot_date: str, total_value: float,
                               unrealized_pnl: float, realized_pnl: float,
                               daily_change_pct: float, num_positions: int) -> bool:
        """Save daily P&L snapshot"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO daily_pnl 
            (snapshot_date, total_portfolio_value, unrealized_pnl, realized_pnl, 
             daily_change_pct, num_positions)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (snapshot_date, total_value, unrealized_pnl, realized_pnl, 
              daily_change_pct, num_positions))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        return success
    
    def get_pnl_history(self, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """Get P&L history within date range"""
        conn = self.get_connection()
        
        query = "SELECT * FROM daily_pnl WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND snapshot_date >= ?"
            params.append(start_date)
        
        if end_date:
            query += " AND snapshot_date <= ?"
            params.append(end_date)
        
        query += " ORDER BY snapshot_date DESC"
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    
    # ==================== UTILITY ====================
    
    def get_stats(self) -> Dict:
        """Get overall database statistics"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Scanner stats
        cursor.execute("SELECT COUNT(DISTINCT scan_date) FROM scanner_results")
        total_scans = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM scanner_results")
        total_scan_results = cursor.fetchone()[0]
        
        # Position stats
        cursor.execute("SELECT COUNT(*) FROM positions WHERE status = 'Open'")
        open_positions = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM positions WHERE status = 'Closed'")
        closed_positions = cursor.fetchone()[0]
        
        # P&L stats
        cursor.execute("SELECT COUNT(*) FROM daily_pnl")
        pnl_snapshots = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_scans': total_scans,
            'total_scan_results': total_scan_results,
            'open_positions': open_positions,
            'closed_positions': closed_positions,
            'pnl_snapshots': pnl_snapshots
        }
    
    def clear_old_scanner_results(self, days_to_keep: int = 90) -> int:
        """Delete scanner results older than specified days"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cutoff_date = datetime.now() - pd.Timedelta(days=days_to_keep)
        cutoff_str = cutoff_date.strftime('%Y-%m-%d')
        
        cursor.execute(
            "DELETE FROM scanner_results WHERE scan_date < ?",
            (cutoff_str,)
        )
        
        rows_deleted = cursor.rowcount
        conn.commit()
        conn.close()
        
        return rows_deleted


# Global instance - can be imported by main.py
db = DatabaseManager()
