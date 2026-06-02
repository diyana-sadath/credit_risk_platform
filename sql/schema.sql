-- ==========================================================================
-- Schema: application_train
-- Database: SQLite  (data/credit_risk.db)
-- Source:   Home Credit Default Risk dataset
-- ==========================================================================

CREATE TABLE IF NOT EXISTS application_train (
    SK_ID_CURR          INTEGER PRIMARY KEY,
    TARGET              INTEGER,
    AMT_INCOME_TOTAL    REAL,
    AMT_CREDIT          REAL,
    AMT_ANNUITY         REAL,
    DAYS_BIRTH          INTEGER,
    DAYS_EMPLOYED       INTEGER,
    NAME_EDUCATION_TYPE TEXT,
    NAME_INCOME_TYPE    TEXT,
    CNT_CHILDREN        INTEGER,
    FLAG_OWN_CAR        TEXT,
    FLAG_OWN_REALTY     TEXT,
    EXT_SOURCE_1        REAL,
    EXT_SOURCE_2        REAL,
    EXT_SOURCE_3        REAL,
    NAME_CONTRACT_TYPE  TEXT
);
