-- Voice AI Clinical Booking - PostgreSQL Schema
-- Migration: Initial schema creation

-- Enable UUID generation
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Patients
CREATE TABLE patients (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    phone VARCHAR(20) UNIQUE NOT NULL,
    preferred_language VARCHAR(5) DEFAULT 'en',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Doctors
CREATE TABLE doctors (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    specialization VARCHAR(100),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Doctor Schedules (available slots)
CREATE TABLE doctor_schedules (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doctor_id UUID REFERENCES doctors(id) NOT NULL,
    date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    is_available BOOLEAN DEFAULT TRUE,
    UNIQUE(doctor_id, date, start_time)
);

-- Appointments
CREATE TABLE appointments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id) NOT NULL,
    doctor_id UUID REFERENCES doctors(id) NOT NULL,
    date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    appointment_type VARCHAR(50),
    status VARCHAR(20) DEFAULT 'confirmed',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(doctor_id, date, start_time, status)
);

-- Interaction History (persistent memory)
CREATE TABLE interaction_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id) NOT NULL,
    session_id VARCHAR(100) NOT NULL,
    summary TEXT,
    intents_used TEXT[],
    language_used VARCHAR(5),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Campaigns
CREATE TABLE campaigns (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    campaign_type VARCHAR(50) NOT NULL,
    patient_id UUID REFERENCES patients(id) NOT NULL,
    message TEXT NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',
    attempts INTEGER DEFAULT 0,
    max_retries INTEGER DEFAULT 2,
    retry_interval_minutes INTEGER DEFAULT 30,
    scheduled_at TIMESTAMPTZ NOT NULL,
    last_attempted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- Indexes for common query patterns
-- ============================================================

-- Doctor schedules: lookup by doctor + date (availability checks)
CREATE INDEX idx_doctor_schedules_doctor_date ON doctor_schedules(doctor_id, date);

-- Doctor schedules: filter available slots
CREATE INDEX idx_doctor_schedules_available ON doctor_schedules(doctor_id, date, is_available) WHERE is_available = TRUE;

-- Appointments: lookup by patient
CREATE INDEX idx_appointments_patient ON appointments(patient_id);

-- Appointments: lookup by doctor + date (conflict detection)
CREATE INDEX idx_appointments_doctor_date ON appointments(doctor_id, date);

-- Appointments: filter confirmed appointments for conflict checks
CREATE INDEX idx_appointments_confirmed ON appointments(doctor_id, date, start_time) WHERE status = 'confirmed';

-- Appointments: lookup by status
CREATE INDEX idx_appointments_status ON appointments(status);

-- Interaction history: lookup by patient (loading patient history)
CREATE INDEX idx_interaction_history_patient ON interaction_history(patient_id);

-- Interaction history: lookup by session
CREATE INDEX idx_interaction_history_session ON interaction_history(session_id);

-- Campaigns: lookup by patient
CREATE INDEX idx_campaigns_patient ON campaigns(patient_id);

-- Campaigns: lookup pending campaigns for scheduler processing
CREATE INDEX idx_campaigns_pending ON campaigns(status, scheduled_at) WHERE status = 'pending';

-- Campaigns: lookup by campaign type
CREATE INDEX idx_campaigns_type ON campaigns(campaign_type);
