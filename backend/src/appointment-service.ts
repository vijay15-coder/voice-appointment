/**
 * Appointment Service - CRUD operations, conflict detection, doctor availability.
 *
 * Uses a DataStore interface for testability: in-memory for tests, PostgreSQL for production.
 */

import { v4 as uuidv4 } from "uuid";
import {
  TimeSlot,
  Appointment,
  BookingParams,
  BookingError,
  CancelResult,
} from "./types";

/** Represents a doctor record in the data store. */
export interface Doctor {
  id: string;
  name: string;
  specialization?: string;
}

/** Represents a schedule slot in the data store. */
export interface ScheduleSlot {
  id: string;
  doctorId: string;
  date: string;
  startTime: string;
  endTime: string;
  isAvailable: boolean;
}

/** Abstraction over the persistence layer. */
export interface DataStore {
  doctors: Doctor[];
  schedules: ScheduleSlot[];
  appointments: Appointment[];
}

/** Creates a fresh empty in-memory data store. */
export function createInMemoryStore(): DataStore {
  return { doctors: [], schedules: [], appointments: [] };
}

function isBookingError(result: Appointment | BookingError): result is BookingError {
  return "code" in result;
}

export { isBookingError };

export class AppointmentService {
  private store: DataStore;

  constructor(store: DataStore) {
    this.store = store;
  }

  /**
   * 4.1 - Query doctor_schedules for available slots on a given date.
   */
  async checkAvailability(doctorId: string, date: string): Promise<TimeSlot[]> {
    return this.store.schedules
      .filter(
        (s) =>
          s.doctorId === doctorId && s.date === date && s.isAvailable
      )
      .map((s) => ({
        doctorId: s.doctorId,
        date: s.date,
        startTime: s.startTime,
        endTime: s.endTime,
      }));
  }

  /**
   * 4.2 - Book an appointment with conflict detection, past-date validation,
   *        and doctor existence check.
   */
  async bookAppointment(
    params: BookingParams
  ): Promise<Appointment | BookingError> {
    // Doctor existence check
    const doctorExists = this.store.doctors.some((d) => d.id === params.doctorId);
    if (!doctorExists) {
      return {
        code: "DOCTOR_NOT_FOUND",
        message: `Doctor with id '${params.doctorId}' not found`,
      };
    }

    // Past date validation
    const now = new Date();
    const requestedDate = new Date(`${params.date}T${params.time}:00`);
    if (requestedDate < now) {
      return {
        code: "PAST_DATE",
        message: "Cannot book an appointment in the past",
      };
    }

    // Conflict detection: check if a confirmed appointment already exists for this slot
    const conflict = this.store.appointments.some(
      (a) =>
        a.doctorId === params.doctorId &&
        a.date === params.date &&
        a.startTime === params.time &&
        a.status === "confirmed"
    );
    if (conflict) {
      const alternatives = await this.getAlternativeSlots(
        params.doctorId,
        params.date,
        3
      );
      return {
        code: "SLOT_CONFLICT",
        message: "The requested time slot is already booked",
        alternativeSlots: alternatives.length > 0 ? alternatives : undefined,
      };
    }

    // Find matching schedule slot and mark unavailable
    const scheduleSlot = this.store.schedules.find(
      (s) =>
        s.doctorId === params.doctorId &&
        s.date === params.date &&
        s.startTime === params.time &&
        s.isAvailable
    );

    const endTime = scheduleSlot ? scheduleSlot.endTime : this.addMinutes(params.time, 30);

    const appointment: Appointment = {
      id: uuidv4(),
      patientId: params.patientId,
      doctorId: params.doctorId,
      date: params.date,
      startTime: params.time,
      endTime,
      appointmentType: params.appointmentType,
      status: "confirmed",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };

    if (scheduleSlot) {
      scheduleSlot.isAvailable = false;
    }

    this.store.appointments.push(appointment);
    return appointment;
  }

  /**
   * 4.3 - Reschedule an appointment with conflict detection and not-found handling.
   */
  async rescheduleAppointment(
    appointmentId: string,
    newDate: string,
    newTime: string
  ): Promise<Appointment | BookingError> {
    const appointment = this.store.appointments.find(
      (a) => a.id === appointmentId && a.status === "confirmed"
    );
    if (!appointment) {
      return {
        code: "INVALID_PARAMS",
        message: `Appointment '${appointmentId}' not found or not in confirmed status`,
      };
    }

    // Past date validation
    const now = new Date();
    const requestedDate = new Date(`${newDate}T${newTime}:00`);
    if (requestedDate < now) {
      return {
        code: "PAST_DATE",
        message: "Cannot reschedule to a past date/time",
      };
    }

    // Conflict detection on the new slot
    const conflict = this.store.appointments.some(
      (a) =>
        a.id !== appointmentId &&
        a.doctorId === appointment.doctorId &&
        a.date === newDate &&
        a.startTime === newTime &&
        a.status === "confirmed"
    );
    if (conflict) {
      const alternatives = await this.getAlternativeSlots(
        appointment.doctorId,
        newDate,
        3
      );
      return {
        code: "SLOT_CONFLICT",
        message: "The new requested time slot is already booked",
        alternativeSlots: alternatives.length > 0 ? alternatives : undefined,
      };
    }

    // Free the old schedule slot
    const oldSlot = this.store.schedules.find(
      (s) =>
        s.doctorId === appointment.doctorId &&
        s.date === appointment.date &&
        s.startTime === appointment.startTime
    );
    if (oldSlot) {
      oldSlot.isAvailable = true;
    }

    // Mark new schedule slot as unavailable
    const newSlot = this.store.schedules.find(
      (s) =>
        s.doctorId === appointment.doctorId &&
        s.date === newDate &&
        s.startTime === newTime &&
        s.isAvailable
    );
    if (newSlot) {
      newSlot.isAvailable = false;
    }

    const endTime = newSlot ? newSlot.endTime : this.addMinutes(newTime, 30);

    // Update the appointment
    appointment.date = newDate;
    appointment.startTime = newTime;
    appointment.endTime = endTime;
    appointment.status = "confirmed";
    appointment.updatedAt = new Date().toISOString();

    return appointment;
  }

  /**
   * 4.4 - Cancel an appointment with not-found and already-cancelled handling.
   */
  async cancelAppointment(appointmentId: string): Promise<CancelResult> {
    const appointment = this.store.appointments.find(
      (a) => a.id === appointmentId
    );
    if (!appointment) {
      return {
        success: false,
        appointmentId,
        message: `Appointment '${appointmentId}' not found`,
      };
    }
    if (appointment.status === "cancelled") {
      return {
        success: false,
        appointmentId,
        message: "Appointment is already cancelled",
      };
    }

    // Free the schedule slot
    const slot = this.store.schedules.find(
      (s) =>
        s.doctorId === appointment.doctorId &&
        s.date === appointment.date &&
        s.startTime === appointment.startTime
    );
    if (slot) {
      slot.isAvailable = true;
    }

    appointment.status = "cancelled";
    appointment.updatedAt = new Date().toISOString();

    return {
      success: true,
      appointmentId,
      message: "Appointment cancelled successfully",
    };
  }

  /**
   * 4.5 - Return up to `count` available slots for a doctor on a date.
   */
  async getAlternativeSlots(
    doctorId: string,
    date: string,
    count: number
  ): Promise<TimeSlot[]> {
    const available = this.store.schedules
      .filter(
        (s) =>
          s.doctorId === doctorId && s.date === date && s.isAvailable
      )
      .sort((a, b) => a.startTime.localeCompare(b.startTime))
      .slice(0, count)
      .map((s) => ({
        doctorId: s.doctorId,
        date: s.date,
        startTime: s.startTime,
        endTime: s.endTime,
      }));
    return available;
  }

  /** Helper: add minutes to an HH:mm time string. */
  private addMinutes(time: string, minutes: number): string {
    const [h, m] = time.split(":").map(Number);
    const totalMinutes = h * 60 + m + minutes;
    const newH = Math.floor(totalMinutes / 60) % 24;
    const newM = totalMinutes % 60;
    return `${String(newH).padStart(2, "0")}:${String(newM).padStart(2, "0")}`;
  }
}
