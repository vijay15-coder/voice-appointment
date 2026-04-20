import type { TimeSlot, Appointment, BookingParams, BookingError, CancelResult } from "./types";

describe("TypeScript types", () => {
  it("should allow creating a valid TimeSlot", () => {
    const slot: TimeSlot = {
      doctorId: "doc-1",
      date: "2025-07-15",
      startTime: "09:00",
      endTime: "09:30",
    };
    expect(slot.doctorId).toBe("doc-1");
    expect(slot.date).toBe("2025-07-15");
  });

  it("should allow creating a valid BookingParams", () => {
    const params: BookingParams = {
      patientId: "pat-1",
      doctorId: "doc-1",
      date: "2025-07-15",
      time: "09:00",
      appointmentType: "general",
    };
    expect(params.patientId).toBe("pat-1");
  });

  it("should allow creating a valid BookingError", () => {
    const error: BookingError = {
      code: "SLOT_CONFLICT",
      message: "Slot already booked",
    };
    expect(error.code).toBe("SLOT_CONFLICT");
  });

  it("should allow creating a valid CancelResult", () => {
    const result: CancelResult = {
      success: true,
      appointmentId: "apt-1",
      message: "Cancelled successfully",
    };
    expect(result.success).toBe(true);
  });
});
