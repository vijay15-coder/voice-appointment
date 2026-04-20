/**
 * Tests for AppointmentService
 *
 * - Property tests (fast-check) for Properties 10, 11, 12
 * - Unit tests for edge cases: doctor-not-found, already-cancelled, no-slots-available
 */

import * as fc from "fast-check";
import {
  AppointmentService,
  createInMemoryStore,
  DataStore,
  isBookingError,
} from "./appointment-service";
import { BookingError, Appointment } from "./types";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeStore(overrides?: Partial<DataStore>): DataStore {
  const store = createInMemoryStore();
  if (overrides?.doctors) store.doctors = overrides.doctors;
  if (overrides?.schedules) store.schedules = overrides.schedules;
  if (overrides?.appointments) store.appointments = overrides.appointments;
  return store;
}

/** Generate a future date string (YYYY-MM-DD) guaranteed to be in the future. */
function futureDateStr(daysAhead: number): string {
  const d = new Date();
  d.setDate(d.getDate() + daysAhead);
  return d.toISOString().split("T")[0];
}

/** Pad a number to 2-digit HH or mm. */
function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

// ---------------------------------------------------------------------------
// 4.6 - Property 10: Conflict Detection Rejects Occupied Slots
// ---------------------------------------------------------------------------

describe("Property 10: Conflict Detection Rejects Occupied Slots", () => {
  /**
   * **Validates: Requirements 4.3, 5.3**
   *
   * For any booking request where the requested doctor+date+time slot is already
   * occupied by a confirmed appointment, the service SHALL reject with SLOT_CONFLICT.
   */
  it("should reject with SLOT_CONFLICT when slot is already booked", async () => {
    await fc.assert(
      fc.asyncProperty(
        // Generate a random hour (8-17) and minute (0 or 30)
        fc.integer({ min: 8, max: 17 }),
        fc.constantFrom(0, 30),
        // Random future day offset (1-60)
        fc.integer({ min: 1, max: 60 }),
        async (hour, minute, dayOffset) => {
          const date = futureDateStr(dayOffset);
          const time = `${pad2(hour)}:${pad2(minute)}`;
          const endTime = minute === 30 ? `${pad2(hour + 1)}:00` : `${pad2(hour)}:30`;
          const doctorId = "doc-conflict";

          const store = makeStore({
            doctors: [{ id: doctorId, name: "Dr. Conflict" }],
            schedules: [
              {
                id: "sched-1",
                doctorId,
                date,
                startTime: time,
                endTime,
                isAvailable: false,
              },
            ],
            appointments: [
              {
                id: "apt-existing",
                patientId: "pat-1",
                doctorId,
                date,
                startTime: time,
                endTime,
                appointmentType: "general",
                status: "confirmed",
                createdAt: new Date().toISOString(),
                updatedAt: new Date().toISOString(),
              },
            ],
          });

          const svc = new AppointmentService(store);
          const result = await svc.bookAppointment({
            patientId: "pat-2",
            doctorId,
            date,
            time,
            appointmentType: "checkup",
          });

          // Must be a BookingError with SLOT_CONFLICT
          expect(isBookingError(result)).toBe(true);
          expect((result as BookingError).code).toBe("SLOT_CONFLICT");
        }
      ),
      { numRuns: 100 }
    );
  });

  /**
   * **Validates: Requirements 5.3**
   *
   * Rescheduling to an occupied slot should also produce SLOT_CONFLICT.
   */
  it("should reject reschedule with SLOT_CONFLICT when new slot is occupied", async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.integer({ min: 8, max: 17 }),
        fc.constantFrom(0, 30),
        fc.integer({ min: 1, max: 60 }),
        async (hour, minute, dayOffset) => {
          const date = futureDateStr(dayOffset);
          const time = `${pad2(hour)}:${pad2(minute)}`;
          const endTime = minute === 30 ? `${pad2(hour + 1)}:00` : `${pad2(hour)}:30`;
          const doctorId = "doc-resc";

          // Original appointment at 08:00
          const origTime = "08:00";
          const origEnd = "08:30";

          const store = makeStore({
            doctors: [{ id: doctorId, name: "Dr. Resc" }],
            schedules: [
              {
                id: "sched-orig",
                doctorId,
                date,
                startTime: origTime,
                endTime: origEnd,
                isAvailable: false,
              },
              {
                id: "sched-target",
                doctorId,
                date,
                startTime: time,
                endTime,
                isAvailable: false,
              },
            ],
            appointments: [
              {
                id: "apt-mine",
                patientId: "pat-1",
                doctorId,
                date,
                startTime: origTime,
                endTime: origEnd,
                appointmentType: "general",
                status: "confirmed",
                createdAt: new Date().toISOString(),
                updatedAt: new Date().toISOString(),
              },
              {
                id: "apt-blocker",
                patientId: "pat-other",
                doctorId,
                date,
                startTime: time,
                endTime,
                appointmentType: "general",
                status: "confirmed",
                createdAt: new Date().toISOString(),
                updatedAt: new Date().toISOString(),
              },
            ],
          });

          const svc = new AppointmentService(store);
          const result = await svc.rescheduleAppointment("apt-mine", date, time);

          expect(isBookingError(result)).toBe(true);
          expect((result as BookingError).code).toBe("SLOT_CONFLICT");
        }
      ),
      { numRuns: 100 }
    );
  });
});

// ---------------------------------------------------------------------------
// 4.7 - Property 11: Past Date Rejection
// ---------------------------------------------------------------------------

describe("Property 11: Past Date Rejection", () => {
  /**
   * **Validates: Requirements 4.4**
   *
   * For any booking request where the requested date is in the past,
   * the service SHALL reject with PAST_DATE.
   */
  it("should reject bookings with past dates with PAST_DATE", async () => {
    await fc.assert(
      fc.asyncProperty(
        // Generate a random past day offset (1-3650 days ago)
        fc.integer({ min: 1, max: 3650 }),
        fc.integer({ min: 0, max: 23 }),
        fc.constantFrom(0, 15, 30, 45),
        async (daysAgo, hour, minute) => {
          const d = new Date();
          d.setDate(d.getDate() - daysAgo);
          const date = d.toISOString().split("T")[0];
          const time = `${pad2(hour)}:${pad2(minute)}`;
          const doctorId = "doc-past";

          const store = makeStore({
            doctors: [{ id: doctorId, name: "Dr. Past" }],
          });

          const svc = new AppointmentService(store);
          const result = await svc.bookAppointment({
            patientId: "pat-1",
            doctorId,
            date,
            time,
            appointmentType: "general",
          });

          expect(isBookingError(result)).toBe(true);
          expect((result as BookingError).code).toBe("PAST_DATE");
        }
      ),
      { numRuns: 100 }
    );
  });
});

// ---------------------------------------------------------------------------
// 4.8 - Property 12: Alternative Slot Suggestion
// ---------------------------------------------------------------------------

describe("Property 12: Alternative Slot Suggestion", () => {
  /**
   * **Validates: Requirements 7.1**
   *
   * For any conflict scenario, the service SHALL return up to 3 available
   * alternative time slots, and each returned slot SHALL be marked as available.
   */
  it("should return up to 3 available alternative slots", async () => {
    await fc.assert(
      fc.asyncProperty(
        // Generate a random number of total schedule slots (1-10)
        fc.integer({ min: 1, max: 10 }),
        // Generate a random number of those that are available (0 to total)
        fc.integer({ min: 0, max: 10 }),
        fc.integer({ min: 1, max: 60 }),
        async (totalSlots, availableCount, dayOffset) => {
          const clampedAvailable = Math.min(availableCount, totalSlots);
          const date = futureDateStr(dayOffset);
          const doctorId = "doc-alt";

          const schedules = [];
          for (let i = 0; i < totalSlots; i++) {
            const hour = 8 + i; // 08:00, 09:00, ...
            if (hour > 20) break;
            schedules.push({
              id: `sched-${i}`,
              doctorId,
              date,
              startTime: `${pad2(hour)}:00`,
              endTime: `${pad2(hour)}:30`,
              isAvailable: i < clampedAvailable,
            });
          }

          const store = makeStore({
            doctors: [{ id: doctorId, name: "Dr. Alt" }],
            schedules,
          });

          const svc = new AppointmentService(store);
          const slots = await svc.getAlternativeSlots(doctorId, date, 3);

          // Should return at most 3
          expect(slots.length).toBeLessThanOrEqual(3);
          // Should return at most the number of available slots
          expect(slots.length).toBeLessThanOrEqual(clampedAvailable);
          // Each returned slot should correspond to an available schedule entry
          for (const slot of slots) {
            const matching = store.schedules.find(
              (s) =>
                s.doctorId === slot.doctorId &&
                s.date === slot.date &&
                s.startTime === slot.startTime &&
                s.isAvailable
            );
            expect(matching).toBeDefined();
          }
        }
      ),
      { numRuns: 100 }
    );
  });
});

// ---------------------------------------------------------------------------
// 4.9 - Unit tests: edge cases
// ---------------------------------------------------------------------------

describe("Unit tests: edge cases", () => {
  const futureDate = futureDateStr(7);

  it("should return DOCTOR_NOT_FOUND when doctor does not exist", async () => {
    const store = makeStore({ doctors: [] });
    const svc = new AppointmentService(store);

    const result = await svc.bookAppointment({
      patientId: "pat-1",
      doctorId: "nonexistent-doc",
      date: futureDate,
      time: "10:00",
      appointmentType: "general",
    });

    expect(isBookingError(result)).toBe(true);
    expect((result as BookingError).code).toBe("DOCTOR_NOT_FOUND");
  });

  it("should return already-cancelled message when cancelling a cancelled appointment", async () => {
    const store = makeStore({
      appointments: [
        {
          id: "apt-cancelled",
          patientId: "pat-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "10:00",
          endTime: "10:30",
          appointmentType: "general",
          status: "cancelled",
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
        },
      ],
    });
    const svc = new AppointmentService(store);

    const result = await svc.cancelAppointment("apt-cancelled");

    expect(result.success).toBe(false);
    expect(result.message).toContain("already cancelled");
  });

  it("should return not-found when cancelling a nonexistent appointment", async () => {
    const store = makeStore();
    const svc = new AppointmentService(store);

    const result = await svc.cancelAppointment("nonexistent-apt");

    expect(result.success).toBe(false);
    expect(result.message).toContain("not found");
  });

  it("should return empty array when no slots are available", async () => {
    const store = makeStore({
      doctors: [{ id: "doc-1", name: "Dr. Empty" }],
      schedules: [
        {
          id: "sched-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "09:00",
          endTime: "09:30",
          isAvailable: false,
        },
        {
          id: "sched-2",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "10:00",
          endTime: "10:30",
          isAvailable: false,
        },
      ],
    });
    const svc = new AppointmentService(store);

    const slots = await svc.getAlternativeSlots("doc-1", futureDate, 3);
    expect(slots).toEqual([]);
  });

  it("should return available slots via checkAvailability", async () => {
    const store = makeStore({
      doctors: [{ id: "doc-1", name: "Dr. Avail" }],
      schedules: [
        {
          id: "sched-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "09:00",
          endTime: "09:30",
          isAvailable: true,
        },
        {
          id: "sched-2",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "10:00",
          endTime: "10:30",
          isAvailable: false,
        },
        {
          id: "sched-3",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "11:00",
          endTime: "11:30",
          isAvailable: true,
        },
      ],
    });
    const svc = new AppointmentService(store);

    const slots = await svc.checkAvailability("doc-1", futureDate);
    expect(slots.length).toBe(2);
    expect(slots[0].startTime).toBe("09:00");
    expect(slots[1].startTime).toBe("11:00");
  });

  it("should successfully book an appointment when slot is free", async () => {
    const store = makeStore({
      doctors: [{ id: "doc-1", name: "Dr. Free" }],
      schedules: [
        {
          id: "sched-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "14:00",
          endTime: "14:30",
          isAvailable: true,
        },
      ],
    });
    const svc = new AppointmentService(store);

    const result = await svc.bookAppointment({
      patientId: "pat-1",
      doctorId: "doc-1",
      date: futureDate,
      time: "14:00",
      appointmentType: "general",
    });

    expect(isBookingError(result)).toBe(false);
    const apt = result as Appointment;
    expect(apt.status).toBe("confirmed");
    expect(apt.doctorId).toBe("doc-1");
    expect(apt.startTime).toBe("14:00");
    // Schedule slot should now be unavailable
    expect(store.schedules[0].isAvailable).toBe(false);
  });

  it("should successfully reschedule an appointment", async () => {
    const store = makeStore({
      doctors: [{ id: "doc-1", name: "Dr. Resc" }],
      schedules: [
        {
          id: "sched-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "09:00",
          endTime: "09:30",
          isAvailable: false,
        },
        {
          id: "sched-2",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "15:00",
          endTime: "15:30",
          isAvailable: true,
        },
      ],
      appointments: [
        {
          id: "apt-resc",
          patientId: "pat-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "09:00",
          endTime: "09:30",
          appointmentType: "general",
          status: "confirmed",
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
        },
      ],
    });
    const svc = new AppointmentService(store);

    const result = await svc.rescheduleAppointment("apt-resc", futureDate, "15:00");

    expect(isBookingError(result)).toBe(false);
    const apt = result as Appointment;
    expect(apt.startTime).toBe("15:00");
    // Old slot freed, new slot taken
    expect(store.schedules[0].isAvailable).toBe(true);
    expect(store.schedules[1].isAvailable).toBe(false);
  });

  it("should return not-found when rescheduling a nonexistent appointment", async () => {
    const store = makeStore({
      doctors: [{ id: "doc-1", name: "Dr. X" }],
    });
    const svc = new AppointmentService(store);

    const result = await svc.rescheduleAppointment("nonexistent", futureDate, "10:00");

    expect(isBookingError(result)).toBe(true);
    expect((result as BookingError).code).toBe("INVALID_PARAMS");
  });

  it("should successfully cancel a confirmed appointment", async () => {
    const store = makeStore({
      doctors: [{ id: "doc-1", name: "Dr. Cancel" }],
      schedules: [
        {
          id: "sched-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "10:00",
          endTime: "10:30",
          isAvailable: false,
        },
      ],
      appointments: [
        {
          id: "apt-cancel",
          patientId: "pat-1",
          doctorId: "doc-1",
          date: futureDate,
          startTime: "10:00",
          endTime: "10:30",
          appointmentType: "general",
          status: "confirmed",
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
        },
      ],
    });
    const svc = new AppointmentService(store);

    const result = await svc.cancelAppointment("apt-cancel");

    expect(result.success).toBe(true);
    expect(store.appointments[0].status).toBe("cancelled");
    expect(store.schedules[0].isAvailable).toBe(true);
  });
});
