/**
 * Appointment Service - TypeScript/Node.js entry point.
 * REST API for appointment CRUD, conflict detection, and doctor availability.
 * Includes seed data and serves a web UI.
 */

import express from "express";
import path from "path";
import {
  AppointmentService,
  createInMemoryStore,
  isBookingError,
} from "./appointment-service";

const app = express();
app.use(express.json());

const PORT = process.env.PORT || 3000;

// --- In-memory store with seed data ---
const store = createInMemoryStore();

// Seed doctors
store.doctors.push(
  { id: "doc-1", name: "Dr. Smith", specialization: "General Medicine" },
  { id: "doc-2", name: "Dr. Patel", specialization: "Cardiology" },
  { id: "doc-3", name: "Dr. Kumar", specialization: "Dermatology" },
  { id: "doc-4", name: "Dr. Sharma", specialization: "Pediatrics" },
);

// Seed schedule slots for the next 7 days
const today = new Date();
for (let dayOffset = 0; dayOffset < 7; dayOffset++) {
  const d = new Date(today);
  d.setDate(d.getDate() + dayOffset);
  const dateStr = d.toISOString().split("T")[0];

  for (const doc of store.doctors) {
    const hours = [9, 10, 11, 14, 15, 16];
    for (const h of hours) {
      store.schedules.push({
        id: `sched-${doc.id}-${dateStr}-${h}`,
        doctorId: doc.id,
        date: dateStr,
        startTime: `${String(h).padStart(2, "0")}:00`,
        endTime: `${String(h).padStart(2, "0")}:30`,
        isAvailable: true,
      });
    }
  }
}

const svc = new AppointmentService(store);

// --- Serve static frontend ---
app.use(express.static(path.join(__dirname, "..", "public")));

// --- Health ---
app.get("/health", (_req, res) => {
  res.json({ status: "ok", service: "appointment-service" });
});

// --- Doctors ---
app.get("/api/doctors", (_req, res) => {
  res.json(store.doctors);
});

// --- Availability ---
app.get("/api/availability/:doctorId", async (req, res) => {
  const { doctorId } = req.params;
  const date = req.query.date as string;
  if (!date) return res.status(400).json({ error: "date query param required" });
  const slots = await svc.checkAvailability(doctorId, date);
  res.json(slots);
});

// --- Book ---
app.post("/api/appointments/book", async (req, res) => {
  const { patientId, doctorId, date, time, appointmentType } = req.body;
  const result = await svc.bookAppointment({
    patientId: patientId || "patient-web",
    doctorId,
    date,
    time,
    appointmentType: appointmentType || "general",
  });
  if (isBookingError(result)) {
    return res.status(409).json(result);
  }
  res.status(201).json(result);
});

// --- Reschedule ---
app.put("/api/appointments/:id/reschedule", async (req, res) => {
  const { id } = req.params;
  const { newDate, newTime } = req.body;
  const result = await svc.rescheduleAppointment(id, newDate, newTime);
  if (isBookingError(result)) {
    return res.status(409).json(result);
  }
  res.json(result);
});

// --- Cancel ---
app.delete("/api/appointments/:id", async (req, res) => {
  const { id } = req.params;
  const result = await svc.cancelAppointment(id);
  res.json(result);
});

// --- List appointments ---
app.get("/api/appointments", (_req, res) => {
  const active = store.appointments.filter((a) => a.status === "confirmed");
  res.json(active);
});

// --- Alternative slots ---
app.get("/api/alternatives/:doctorId", async (req, res) => {
  const { doctorId } = req.params;
  const date = req.query.date as string;
  if (!date) return res.status(400).json({ error: "date query param required" });
  const slots = await svc.getAlternativeSlots(doctorId, date, 3);
  res.json(slots);
});

app.listen(PORT, () => {
  console.log(`Appointment Service running on http://localhost:${PORT}`);
  console.log(`Open http://localhost:${PORT} in your browser to use the app`);
});

export default app;
