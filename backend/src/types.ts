/**
 * Core TypeScript types for the Appointment Service.
 */

export interface TimeSlot {
  doctorId: string;
  date: string; // ISO 8601
  startTime: string; // HH:mm
  endTime: string; // HH:mm
}

export interface Appointment {
  id: string;
  patientId: string;
  doctorId: string;
  date: string;
  startTime: string;
  endTime: string;
  appointmentType: string;
  status: "confirmed" | "cancelled" | "rescheduled" | "completed";
  createdAt: string;
  updatedAt: string;
}

export interface BookingParams {
  patientId: string;
  doctorId: string;
  date: string; // ISO 8601 date
  time: string; // HH:mm format
  appointmentType: string;
}

export type BookingError = {
  code: "SLOT_CONFLICT" | "PAST_DATE" | "DOCTOR_NOT_FOUND" | "INVALID_PARAMS";
  message: string;
  alternativeSlots?: TimeSlot[];
};

export interface CancelResult {
  success: boolean;
  appointmentId: string;
  message: string;
}
