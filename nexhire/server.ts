import 'dotenv/config';
import express from 'express';
import crypto from 'node:crypto';
import path from 'node:path';
import fs from 'node:fs';
import multer from 'multer';
import { PDFParse } from 'pdf-parse';
import { createServer as createViteServer } from 'vite';
import { db, seedDatabaseIfEmpty } from './server/db.ts';
import {
  analyzeResumeWithAI,
  classifyCandidateCluster,
  computeDeterministicCompatibility,
  cosineSimilarityStrings,
  evaluateMockAnswer,
  generateMockInterviewQuestions,
  generateMockInterviewSummary,
  generateRecruiterInterviewPack,
  interpretSearchQueryWithAI,
  scoreCompatibilityWithAI,
} from './server/ai.ts';
import type {
  ActivityItem,
  AIInsightsPayload,
  ApplicationRecord,
  AuthUser,
  CandidateProfile,
  JobListing,
  RankedCandidate,
  UserRole,
} from './src/types.ts';

seedDatabaseIfEmpty();

const SESSION_SECRET = process.env.SESSION_SECRET?.trim() || crypto.randomBytes(32).toString('hex');
const TOKEN_TTL_MS = 1000 * 60 * 60 * 12;

interface AuthenticatedRequest extends express.Request {
  authUser?: AuthUser;
}

function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

function verifyPassword(password: string, storedHash: string): boolean {
  const parts = storedHash.split(':');
  if (parts.length !== 2) return false;
  const [salt, originalHex] = parts;
  const derived = crypto.scryptSync(password, salt, 64);
  const original = Buffer.from(originalHex, 'hex');
  if (derived.length !== original.length) return false;
  return crypto.timingSafeEqual(derived, original);
}

function signToken(user: AuthUser): string {
  const payload = {
    ...user,
    exp: Date.now() + TOKEN_TTL_MS,
  };
  const body = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(body).digest('base64url');
  return `${body}.${sig}`;
}

function verifyToken(token: string): AuthUser | null {
  const dotIdx = token.indexOf('.');
  if (dotIdx <= 0) return null;
  const body = token.slice(0, dotIdx);
  const sig = token.slice(dotIdx + 1);
  const expectedSig = crypto.createHmac('sha256', SESSION_SECRET).update(body).digest('base64url');
  const sigBuf = Buffer.from(sig, 'utf8');
  const expectedBuf = Buffer.from(expectedSig, 'utf8');
  if (sigBuf.length !== expectedBuf.length || !crypto.timingSafeEqual(sigBuf, expectedBuf)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(body, 'base64url').toString('utf8')) as AuthUser & { exp: number };
    if (!parsed.exp || parsed.exp < Date.now()) return null;
    return {
      id: parsed.id,
      name: parsed.name,
      email: parsed.email,
      role: parsed.role,
      company: parsed.company,
      jobTitle: parsed.jobTitle,
      candidateId: parsed.candidateId,
    };
  } catch {
    return null;
  }
}

function rowToAuthUser(row: Record<string, unknown>): AuthUser {
  return {
    id: Number(row.id),
    name: String(row.name),
    email: String(row.email),
    role: String(row.role) as UserRole,
    company: String(row.company || ''),
    jobTitle: String(row.job_title || ''),
    candidateId: row.candidate_id !== null && row.candidate_id !== undefined ? Number(row.candidate_id) : null,
  };
}

function requireAuth(req: AuthenticatedRequest, res: express.Response, next: express.NextFunction): void {
  const header = req.headers.authorization || '';
  if (!header.startsWith('Bearer ')) {
    res.status(401).json({ error: 'Authentication required. Please sign in.' });
    return;
  }
  const token = header.slice('Bearer '.length).trim();
  const user = verifyToken(token);
  if (!user) {
    res.status(401).json({ error: 'Session expired or invalid. Please sign in again.' });
    return;
  }
  req.authUser = user;
  next();
}

function requireRole(role: UserRole) {
  return (req: AuthenticatedRequest, res: express.Response, next: express.NextFunction): void => {
    if (!req.authUser) {
      res.status(401).json({ error: 'Authentication required.' });
      return;
    }
    if (req.authUser.role !== role) {
      res.status(403).json({ error: `This action requires a ${role} account.` });
      return;
    }
    next();
  };
}

const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const app = express();
app.use(express.json({ limit: '5mb' }));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 8 * 1024 * 1024 },
});

function rowToCandidate(row: Record<string, unknown>): CandidateProfile {
  return {
    id: Number(row.id),
    name: String(row.name),
    email: String(row.email),
    title: String(row.title),
    location: String(row.location),
    experienceYears: Number(row.experience_years),
    education: String(row.education),
    skills: JSON.parse(String(row.skills_json || '[]')),
    experienceSummary: String(row.experience_summary),
    projects: JSON.parse(String(row.projects_json || '[]')),
    certifications: JSON.parse(String(row.certifications_json || '[]')),
    resumeText: String(row.resume_text),
    resumeAnalyzed: Boolean(row.resume_analyzed),
    profileCompletion: Number(row.profile_completion),
    avatarUrl: String(row.avatar_url || ''),
    createdAt: String(row.created_at),
  };
}

function rowToJob(row: Record<string, unknown>): JobListing {
  return {
    id: Number(row.id),
    title: String(row.title),
    company: String(row.company),
    description: String(row.description),
    requiredSkills: JSON.parse(String(row.required_skills_json || '[]')),
    experienceYears: Number(row.experience_years),
    education: String(row.education),
    location: String(row.location),
    salaryMin: Number(row.salary_min),
    salaryMax: Number(row.salary_max),
    salaryRange: String(row.salary_range),
    status: (String(row.status) as JobListing['status']) || 'Active',
    createdAt: String(row.created_at),
  };
}

function logActivity(role: 'candidate' | 'recruiter', actorId: number, description: string): void {
  db.prepare('INSERT INTO activities (role, actor_id, description, created_at) VALUES (?, ?, ?, ?)').run(
    role,
    actorId,
    description,
    new Date().toISOString()
  );
}

// Health & AI status
app.get('/api/health', (_req, res) => {
  const hasGemini = Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY');
  res.json({ ok: true, geminiConfigured: hasGemini, database: 'sqlite' });
});

// Authentication: Register (Candidate & Recruiter), Login, Forgot Password, Current User
app.post('/api/auth/register', (req, res) => {
  const role = String(req.body.role || '').trim();
  const name = String(req.body.name || '').trim();
  const email = String(req.body.email || '').trim().toLowerCase();
  const password = String(req.body.password || '');

  if (role !== 'candidate' && role !== 'recruiter') {
    res.status(400).json({ error: 'Invalid registration role.' });
    return;
  }
  if (name.length < 2) {
    res.status(400).json({ error: 'Full name must be at least 2 characters.' });
    return;
  }
  if (!EMAIL_REGEX.test(email)) {
    res.status(400).json({ error: 'Please enter a valid email address.' });
    return;
  }
  if (password.length < 8) {
    res.status(400).json({ error: 'Password must be at least 8 characters long.' });
    return;
  }

  const existingUser = db.prepare('SELECT id FROM users WHERE email = ?').get(email);
  if (existingUser) {
    res.status(409).json({ error: 'An account with this email address already exists.' });
    return;
  }

  const now = new Date().toISOString();
  const passwordHash = hashPassword(password);

  if (role === 'candidate') {
    const title = String(req.body.title || '').trim();
    const location = String(req.body.location || 'Remote').trim() || 'Remote';
    const experienceYears = Math.max(0, Math.min(50, Number(req.body.experienceYears) || 0));
    if (title.length < 2) {
      res.status(400).json({ error: 'Please enter your target role or professional title.' });
      return;
    }

    const existingCandidate = db.prepare('SELECT id FROM candidates WHERE email = ?').get(email) as { id: number } | undefined;
    let candidateId: number;
    if (existingCandidate) {
      candidateId = Number(existingCandidate.id);
    } else {
      const candInsert = db
        .prepare(
          `INSERT INTO candidates (
            name, email, title, location, experience_years, education,
            skills_json, experience_summary, projects_json, certifications_json,
            resume_text, resume_analyzed, profile_completion, avatar_url, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 35, '', ?)`
        )
        .run(
          name,
          email,
          title,
          location,
          experienceYears,
          'Education pending resume upload',
          JSON.stringify([]),
          `${experienceYears} years experience as ${title}. Upload or paste your resume to extract skills and projects.`,
          JSON.stringify([]),
          JSON.stringify([]),
          '',
          now
        );
      candidateId = Number(candInsert.lastInsertRowid);
    }

    const userInsert = db
      .prepare(
        `INSERT INTO users (name, email, password_hash, role, company, job_title, candidate_id, created_at)
         VALUES (?, ?, ?, 'candidate', '', ?, ?, ?)`
      )
      .run(name, email, passwordHash, title, candidateId, now);

    const userRow = db.prepare('SELECT * FROM users WHERE id = ?').get(Number(userInsert.lastInsertRowid)) as Record<string, unknown>;
    const authUser = rowToAuthUser(userRow);
    logActivity('candidate', candidateId, 'Registered candidate account on NexHire');
    res.status(201).json({ token: signToken(authUser), user: authUser });
    return;
  }

  const company = String(req.body.company || '').trim();
  const jobTitle = String(req.body.jobTitle || '').trim();
  if (company.length < 2) {
    res.status(400).json({ error: 'Please enter your company or organization name.' });
    return;
  }
  if (jobTitle.length < 2) {
    res.status(400).json({ error: 'Please enter your job title.' });
    return;
  }

  const userInsert = db
    .prepare(
      `INSERT INTO users (name, email, password_hash, role, company, job_title, candidate_id, created_at)
       VALUES (?, ?, ?, 'recruiter', ?, ?, NULL, ?)`
    )
    .run(name, email, passwordHash, company, jobTitle, now);

  const userRow = db.prepare('SELECT * FROM users WHERE id = ?').get(Number(userInsert.lastInsertRowid)) as Record<string, unknown>;
  const authUser = rowToAuthUser(userRow);
  logActivity('recruiter', authUser.id, `Recruiter ${name} (${company}) joined NexHire`);
  res.status(201).json({ token: signToken(authUser), user: authUser });
});

app.post('/api/auth/login', (req, res) => {
  const email = String(req.body.email || '').trim().toLowerCase();
  const password = String(req.body.password || '');

  if (!EMAIL_REGEX.test(email)) {
    res.status(400).json({ error: 'Please enter a valid email address.' });
    return;
  }
  if (!password) {
    res.status(400).json({ error: 'Please enter your password.' });
    return;
  }

  const row = db.prepare('SELECT * FROM users WHERE email = ?').get(email) as Record<string, unknown> | undefined;
  if (!row || !verifyPassword(password, String(row.password_hash))) {
    res.status(401).json({ error: 'Invalid email address or password.' });
    return;
  }

  const authUser = rowToAuthUser(row);
  res.json({ token: signToken(authUser), user: authUser });
});

app.post('/api/auth/forgot-password', (req, res) => {
  const email = String(req.body.email || '').trim().toLowerCase();
  if (!EMAIL_REGEX.test(email)) {
    res.status(400).json({ error: 'Please enter a valid email address.' });
    return;
  }

  const existing = db.prepare('SELECT id FROM users WHERE email = ?').get(email);
  if (existing) {
    const rawToken = crypto.randomBytes(24).toString('hex');
    const tokenHash = crypto.createHash('sha256').update(rawToken).digest('hex');
    const now = new Date();
    const expiresAt = new Date(now.getTime() + 3600000).toISOString();
    db.prepare(
      'INSERT INTO password_resets (email, token_hash, expires_at, used, created_at) VALUES (?, ?, ?, 0, ?)'
    ).run(email, tokenHash, expiresAt, now.toISOString());
  }

  res.json({
    ok: true,
    message: `If an account is registered for ${email}, password reset instructions have been sent.`,
  });
});

app.get('/api/auth/me', requireAuth, (req: AuthenticatedRequest, res) => {
  res.json({ user: req.authUser });
});

// Candidates (recruiters can list all; candidates can access only their own record)
app.get('/api/candidates', requireAuth, requireRole('recruiter'), (_req, res) => {
  const rows = db.prepare('SELECT * FROM candidates ORDER BY id ASC').all() as Record<string, unknown>[];
  res.json(rows.map(rowToCandidate));
});

app.get('/api/candidates/:id', requireAuth, (req: AuthenticatedRequest, res) => {
  const requestedId = Number(req.params.id);
  if (req.authUser?.role === 'candidate' && req.authUser.candidateId !== requestedId) {
    res.status(403).json({ error: 'You can only view your own candidate profile.' });
    return;
  }
  const row = db.prepare('SELECT * FROM candidates WHERE id = ?').get(requestedId) as Record<string, unknown> | undefined;
  if (!row) {
    res.status(404).json({ error: 'Candidate not found' });
    return;
  }
  res.json(rowToCandidate(row));
});

// Resume Upload & AI Analysis (PDF or manual text)
app.post('/api/resume/analyze', requireAuth, requireRole('candidate'), upload.single('resumeFile'), async (req: AuthenticatedRequest, res) => {
  try {
    const candidateId = Number(req.authUser?.candidateId || 0);
    if (!candidateId) {
      res.status(400).json({ error: 'Candidate profile not linked to this account.' });
      return;
    }
    const manualText = String(req.body.manualText || '').trim();
    let extractedText = manualText;
    let pdfBase64: string | undefined;
    let fileName: string | undefined;

    if (req.file) {
      fileName = req.file.originalname;
      if (req.file.mimetype === 'application/pdf' || fileName.toLowerCase().endsWith('.pdf')) {
        pdfBase64 = req.file.buffer.toString('base64');
        try {
          const parser = new PDFParse({ data: req.file.buffer });
          const parsedPdf = await parser.getText();
          await parser.destroy().catch(() => {});
          if (parsedPdf?.text && parsedPdf.text.trim().length > 20) {
            extractedText = parsedPdf.text.trim();
          }
        } catch {
          // Keep manualText or let Gemini parse PDF directly
        }
      } else {
        extractedText = req.file.buffer.toString('utf-8').trim();
      }
    }

    if (!extractedText && !pdfBase64) {
      res.status(400).json({ error: 'Please upload a PDF/TXT resume or paste resume text to analyze.' });
      return;
    }

    const analysis = await analyzeResumeWithAI({
      resumeText: extractedText,
      pdfBase64,
      fileName,
    });

    const completion = Math.min(
      100,
      55 +
        (analysis.skills.length > 0 ? 15 : 0) +
        (analysis.projects.length > 0 ? 12 : 0) +
        (analysis.education ? 10 : 0) +
        (analysis.certifications.length > 0 ? 8 : 0)
    );

    const existing = db.prepare('SELECT * FROM candidates WHERE id = ?').get(candidateId) as Record<string, unknown> | undefined;
    if (existing) {
      db.prepare(`
        UPDATE candidates
        SET name = ?, education = ?, skills_json = ?, experience_summary = ?,
            experience_years = ?, projects_json = ?, certifications_json = ?,
            resume_text = ?, resume_analyzed = 1, profile_completion = ?
        WHERE id = ?
      `).run(
        analysis.name || String(existing.name),
        analysis.education || String(existing.education),
        JSON.stringify(analysis.skills),
        analysis.experience,
        analysis.experienceYears,
        JSON.stringify(analysis.projects),
        JSON.stringify(analysis.certifications),
        extractedText || analysis.summary,
        completion,
        candidateId
      );
      logActivity('candidate', candidateId, `Analyzed resume (${analysis.skills.length} skills extracted)`);
    }

    const updatedRow = db.prepare('SELECT * FROM candidates WHERE id = ?').get(candidateId) as Record<string, unknown> | undefined;
    res.json({
      analysis,
      candidate: updatedRow ? rowToCandidate(updatedRow) : null,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Failed to analyze resume';
    res.status(500).json({ error: message });
  }
});

// Jobs CRUD + Compatibility enrichment for a candidate
app.get('/api/jobs', requireAuth, (req: AuthenticatedRequest, res) => {
  const candidateId =
    req.authUser?.role === 'candidate'
      ? req.authUser.candidateId
      : req.query.candidateId
        ? Number(req.query.candidateId)
        : null;
  const rows = db.prepare('SELECT * FROM jobs ORDER BY id DESC').all() as Record<string, unknown>[];
  const jobs = rows.map(rowToJob);

  if (candidateId) {
    const cRow = db.prepare('SELECT * FROM candidates WHERE id = ?').get(candidateId) as Record<string, unknown> | undefined;
    if (cRow) {
      const candidate = rowToCandidate(cRow);
      const enriched = jobs.map((job) => {
        const comp = computeDeterministicCompatibility(candidate, job);
        return {
          ...job,
          compatibilityScore: comp.overallScore,
          matchingSkills: comp.matchingSkills,
          missingSkills: comp.missingSkills,
        };
      });
      enriched.sort((a, b) => (b.compatibilityScore ?? 0) - (a.compatibilityScore ?? 0));
      res.json(enriched);
      return;
    }
  }

  res.json(jobs);
});

app.post('/api/jobs', requireAuth, requireRole('recruiter'), (req: AuthenticatedRequest, res) => {
  const { title, company, description, requiredSkills, experienceYears, education, location, salaryMin, salaryMax } = req.body;
  if (!title?.trim() || !company?.trim() || !description?.trim()) {
    res.status(400).json({ error: 'Job title, company, and description are required.' });
    return;
  }

  const skillsArray = Array.isArray(requiredSkills)
    ? requiredSkills.map((s: string) => s.trim()).filter(Boolean)
    : String(requiredSkills || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

  const minSal = Number(salaryMin) || 80000;
  const maxSal = Number(salaryMax) || Math.max(minSal + 25000, 110000);
  const salaryRange = `$${Math.round(minSal / 1000)}k – $${Math.round(maxSal / 1000)}k`;
  const now = new Date().toISOString();

  const result = db
    .prepare(
      `INSERT INTO jobs (title, company, description, required_skills_json, experience_years, education, location, salary_min, salary_max, salary_range, status, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Active', ?)`
    )
    .run(
      title.trim(),
      company.trim(),
      description.trim(),
      JSON.stringify(skillsArray),
      Number(experienceYears) || 0,
      String(education || 'Bachelor degree in Computer Science or equivalent'),
      String(location || 'Remote'),
      minSal,
      maxSal,
      salaryRange,
      now
    );

  logActivity('recruiter', req.authUser?.id || 1, `Created job listing: ${title.trim()} at ${company.trim()}`);
  const created = db.prepare('SELECT * FROM jobs WHERE id = ?').get(Number(result.lastInsertRowid)) as Record<string, unknown>;
  res.status(201).json(rowToJob(created));
});

app.put('/api/jobs/:id', requireAuth, requireRole('recruiter'), (req: AuthenticatedRequest, res) => {
  const jobId = Number(req.params.id);
  const existing = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId) as Record<string, unknown> | undefined;
  if (!existing) {
    res.status(404).json({ error: 'Job listing not found.' });
    return;
  }

  const { title, company, description, requiredSkills, experienceYears, education, location, salaryMin, salaryMax, status } = req.body;
  const skillsArray = Array.isArray(requiredSkills)
    ? requiredSkills.map((s: string) => s.trim()).filter(Boolean)
    : String(requiredSkills || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

  const minSal = Number(salaryMin) || Number(existing.salary_min);
  const maxSal = Number(salaryMax) || Number(existing.salary_max);
  const salaryRange = `$${Math.round(minSal / 1000)}k – $${Math.round(maxSal / 1000)}k`;

  db.prepare(
    `UPDATE jobs
     SET title = ?, company = ?, description = ?, required_skills_json = ?,
         experience_years = ?, education = ?, location = ?,
         salary_min = ?, salary_max = ?, salary_range = ?, status = ?
     WHERE id = ?`
  ).run(
    String(title || existing.title).trim(),
    String(company || existing.company).trim(),
    String(description || existing.description).trim(),
    JSON.stringify(skillsArray.length > 0 ? skillsArray : JSON.parse(String(existing.required_skills_json))),
    Number(experienceYears ?? existing.experience_years),
    String(education || existing.education).trim(),
    String(location || existing.location).trim(),
    minSal,
    maxSal,
    salaryRange,
    String(status || existing.status),
    jobId
  );

  logActivity('recruiter', req.authUser?.id || 1, `Updated job listing: ${String(title || existing.title).trim()}`);
  const updated = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId) as Record<string, unknown>;
  res.json(rowToJob(updated));
});

app.delete('/api/jobs/:id', requireAuth, requireRole('recruiter'), (req: AuthenticatedRequest, res) => {
  const jobId = Number(req.params.id);
  const existing = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId) as Record<string, unknown> | undefined;
  if (!existing) {
    res.status(404).json({ error: 'Job listing not found.' });
    return;
  }
  db.prepare('DELETE FROM jobs WHERE id = ?').run(jobId);
  logActivity('recruiter', req.authUser?.id || 1, `Deleted job listing: ${String(existing.title)}`);
  res.json({ deleted: true, id: jobId });
});

// Applications
app.get('/api/applications', requireAuth, (req: AuthenticatedRequest, res) => {
  const candidateId =
    req.authUser?.role === 'candidate'
      ? req.authUser.candidateId
      : req.query.candidateId
        ? Number(req.query.candidateId)
        : null;
  const jobId = req.query.jobId ? Number(req.query.jobId) : null;

  let sql = `
    SELECT a.*,
           c.name as candidate_name, c.title as candidate_title, c.skills_json as candidate_skills_json,
           c.experience_years as candidate_experience, c.education as candidate_education,
           j.title as job_title, j.company as company, j.location as location
    FROM applications a
    JOIN candidates c ON c.id = a.candidate_id
    JOIN jobs j ON j.id = a.job_id
  `;
  const conditions: string[] = [];
  const params: number[] = [];
  if (candidateId) {
    conditions.push('a.candidate_id = ?');
    params.push(candidateId);
  }
  if (jobId) {
    conditions.push('a.job_id = ?');
    params.push(jobId);
  }
  if (conditions.length > 0) {
    sql += ' WHERE ' + conditions.join(' AND ');
  }
  sql += ' ORDER BY a.updated_at DESC';

  const rows = db.prepare(sql).all(...params) as Record<string, unknown>[];
  const mapped: ApplicationRecord[] = rows.map((r) => ({
    id: Number(r.id),
    candidateId: Number(r.candidate_id),
    jobId: Number(r.job_id),
    status: String(r.status) as ApplicationRecord['status'],
    compatibilityScore: Number(r.compatibility_score),
    appliedAt: String(r.applied_at),
    updatedAt: String(r.updated_at),
    notes: String(r.notes || ''),
    candidateName: String(r.candidate_name),
    candidateTitle: String(r.candidate_title),
    candidateSkills: JSON.parse(String(r.candidate_skills_json || '[]')),
    candidateExperience: Number(r.candidate_experience),
    candidateEducation: String(r.candidate_education),
    jobTitle: String(r.job_title),
    company: String(r.company),
    location: String(r.location),
  }));
  res.json(mapped);
});

app.post('/api/applications', requireAuth, requireRole('candidate'), (req: AuthenticatedRequest, res) => {
  const candidateId = Number(req.authUser?.candidateId || 0);
  const jobId = Number(req.body.jobId);
  if (!candidateId || !jobId) {
    res.status(400).json({ error: 'Valid candidate profile and jobId are required.' });
    return;
  }

  const cRow = db.prepare('SELECT * FROM candidates WHERE id = ?').get(candidateId) as Record<string, unknown> | undefined;
  const jRow = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId) as Record<string, unknown> | undefined;
  if (!cRow || !jRow) {
    res.status(404).json({ error: 'Candidate or Job not found.' });
    return;
  }

  const existing = db.prepare('SELECT id FROM applications WHERE candidate_id = ? AND job_id = ?').get(candidateId, jobId);
  if (existing) {
    res.status(409).json({ error: 'You have already applied to this position.' });
    return;
  }

  const candidate = rowToCandidate(cRow);
  const job = rowToJob(jRow);
  const comp = computeDeterministicCompatibility(candidate, job);
  const now = new Date().toISOString();

  const insert = db
    .prepare(
      `INSERT INTO applications (candidate_id, job_id, status, compatibility_score, applied_at, updated_at, notes)
       VALUES (?, ?, 'Applied', ?, ?, ?, ?)`
    )
    .run(candidateId, jobId, comp.overallScore, now, now, `Submitted via Candidate Portal (${comp.overallScore}% ATS match)`);

  logActivity('candidate', candidateId, `Applied for ${job.title} at ${job.company} (${comp.overallScore}% match)`);
  logActivity('recruiter', 1, `New application from ${candidate.name} for ${job.title}`);

  res.status(201).json({
    id: Number(insert.lastInsertRowid),
    candidateId,
    jobId,
    status: 'Applied',
    compatibilityScore: comp.overallScore,
    appliedAt: now,
    updatedAt: now,
  });
});

app.patch('/api/applications/:id', requireAuth, requireRole('recruiter'), (req: AuthenticatedRequest, res) => {
  const appId = Number(req.params.id);
  const { status, notes } = req.body;
  const validStatuses = ['Applied', 'Under Review', 'Shortlisted', 'Interview Scheduled', 'Selected', 'Rejected'];
  if (!validStatuses.includes(status)) {
    res.status(400).json({ error: 'Invalid application status.' });
    return;
  }

  const existing = db
    .prepare(
      `SELECT a.*, c.name as candidate_name, j.title as job_title
       FROM applications a
       JOIN candidates c ON c.id = a.candidate_id
       JOIN jobs j ON j.id = a.job_id
       WHERE a.id = ?`
    )
    .get(appId) as Record<string, unknown> | undefined;

  if (!existing) {
    res.status(404).json({ error: 'Application not found.' });
    return;
  }

  const now = new Date().toISOString();
  db.prepare('UPDATE applications SET status = ?, notes = ?, updated_at = ? WHERE id = ?').run(
    status,
    notes !== undefined ? String(notes) : String(existing.notes || ''),
    now,
    appId
  );

  logActivity('recruiter', 1, `Updated ${String(existing.candidate_name)} (${String(existing.job_title)}) to ${status}`);
  res.json({ id: appId, status, updatedAt: now });
});

// Compatibility Scoring (AI + Fallback)
app.post('/api/ai/compatibility', requireAuth, async (req: AuthenticatedRequest, res) => {
  try {
    const candidateId =
      req.authUser?.role === 'candidate'
        ? Number(req.authUser.candidateId || 0)
        : Number(req.body.candidateId || 1);
    const jobId = req.body.jobId ? Number(req.body.jobId) : null;
    const customDescription = String(req.body.customDescription || '').trim();

    const cRow = db.prepare('SELECT * FROM candidates WHERE id = ?').get(candidateId) as Record<string, unknown> | undefined;
    if (!cRow) {
      res.status(404).json({ error: 'Candidate not found.' });
      return;
    }
    const candidate = rowToCandidate(cRow);

    let targetJob: Pick<JobListing, 'title' | 'description' | 'requiredSkills' | 'experienceYears' | 'education'>;
    if (jobId) {
      const jRow = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId) as Record<string, unknown> | undefined;
      if (!jRow) {
        res.status(404).json({ error: 'Selected job not found.' });
        return;
      }
      targetJob = rowToJob(jRow);
    } else if (customDescription) {
      const extractedSkills = ['Python', 'Java', 'TypeScript', 'React', 'SQL', 'AWS', 'Docker', 'Kubernetes', 'FastAPI', 'Spring Boot', 'PyTorch', 'Power BI', 'Tailwind CSS', 'Git', 'REST APIs']
        .filter((s) => customDescription.toLowerCase().includes(s.toLowerCase()));
      targetJob = {
        title: String(req.body.customTitle || 'Custom Target Role'),
        description: customDescription,
        requiredSkills: extractedSkills.length > 0 ? extractedSkills : ['Python', 'SQL', 'REST APIs', 'Git'],
        experienceYears: 2,
        education: 'Bachelor degree in Computer Science or related field',
      };
    } else {
      res.status(400).json({ error: 'Select a job or paste a job description.' });
      return;
    }

    const result = await scoreCompatibilityWithAI(candidate, targetJob);
    logActivity('candidate', candidateId, `Ran ATS compatibility check for ${targetJob.title} (${result.overallScore}/100)`);
    res.json(result);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Compatibility evaluation failed' });
  }
});

// AI Mock Interview Endpoints
app.post('/api/ai/mock-interview/start', requireAuth, requireRole('candidate'), async (req, res) => {
  const { jobRole, interviewType, difficulty } = req.body;
  if (!jobRole) {
    res.status(400).json({ error: 'Job role is required.' });
    return;
  }
  const result = await generateMockInterviewQuestions({
    jobRole: String(jobRole),
    interviewType: String(interviewType || 'Mixed'),
    difficulty: String(difficulty || 'Intermediate'),
  });
  res.json(result);
});

app.post('/api/ai/mock-interview/evaluate', requireAuth, requireRole('candidate'), async (req, res) => {
  const { jobRole, difficulty, question, expectedPoints, answer } = req.body;
  if (!answer?.trim()) {
    res.status(400).json({ error: 'Please provide an answer before submitting.' });
    return;
  }
  const result = await evaluateMockAnswer({
    jobRole: String(jobRole || 'Software Engineer'),
    difficulty: String(difficulty || 'Intermediate'),
    question: String(question || ''),
    expectedPoints: Array.isArray(expectedPoints) ? expectedPoints : [],
    answer: String(answer),
  });
  res.json(result);
});

app.post('/api/ai/mock-interview/summary', requireAuth, requireRole('candidate'), async (req: AuthenticatedRequest, res) => {
  const { jobRole, interviewType, difficulty, evaluations } = req.body;
  const candidateId = Number(req.authUser?.candidateId || 0);
  const report = await generateMockInterviewSummary({
    jobRole: String(jobRole || 'Software Engineer'),
    interviewType: String(interviewType || 'Mixed'),
    difficulty: String(difficulty || 'Intermediate'),
    evaluations: Array.isArray(evaluations) ? evaluations : [],
  });

  if (candidateId) {
    db.prepare(
      `INSERT INTO mock_interviews (candidate_id, job_role, interview_type, difficulty, score, summary, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`
    ).run(
      candidateId,
      String(jobRole),
      String(interviewType),
      String(difficulty),
      report.overallScore,
      report.feedback,
      new Date().toISOString()
    );
    logActivity('candidate', candidateId, `Completed ${difficulty} ${interviewType} mock interview for ${jobRole} (${report.overallScore}/100)`);
  }
  res.json(report);
});

app.get('/api/mock-interviews', requireAuth, requireRole('candidate'), (req: AuthenticatedRequest, res) => {
  const candidateId = Number(req.authUser?.candidateId || 0);
  const rows = db
    .prepare('SELECT * FROM mock_interviews WHERE candidate_id = ? ORDER BY id DESC LIMIT 10')
    .all(candidateId) as Record<string, unknown>[];
  res.json(rows);
});

// Recruiter AI Candidate Search & Ranking
app.post('/api/ai/search-candidates', requireAuth, requireRole('recruiter'), async (req, res) => {
  const query = String(req.body.query || '').trim();
  const jobId = req.body.jobId ? Number(req.body.jobId) : null;

  const candidateRows = db.prepare('SELECT * FROM candidates ORDER BY id ASC').all() as Record<string, unknown>[];
  const candidates = candidateRows.map(rowToCandidate);

  if (jobId) {
    const jRow = db.prepare('SELECT * FROM jobs WHERE id = ?').get(jobId) as Record<string, unknown> | undefined;
    if (!jRow) {
      res.status(404).json({ error: 'Job not found.' });
      return;
    }
    const job = rowToJob(jRow);
    const ranked: RankedCandidate[] = candidates
      .map((c) => {
        const comp = computeDeterministicCompatibility(c, job);
        const cluster = classifyCandidateCluster(c.skills);
        return {
          ...c,
          compatibilityScore: comp.overallScore,
          matchingSkills: comp.matchingSkills,
          missingSkills: comp.missingSkills,
          clusterLabel: cluster.clusterName,
          matchRationale: comp.explanation,
        };
      })
      .sort((a, b) => b.compatibilityScore - a.compatibilityScore);

    res.json({ candidates: ranked, aiMode: 'demo_fallback', interpretedTerms: job.requiredSkills });
    return;
  }

  if (!query) {
    const all: RankedCandidate[] = candidates.map((c) => {
      const cluster = classifyCandidateCluster(c.skills);
      return {
        ...c,
        compatibilityScore: c.profileCompletion,
        matchingSkills: c.skills.slice(0, 4),
        missingSkills: [],
        clusterLabel: cluster.clusterName,
        matchRationale: c.experienceSummary,
      };
    });
    res.json({ candidates: all, aiMode: 'demo_fallback', interpretedTerms: [] });
    return;
  }

  const interpretation = await interpretSearchQueryWithAI(query);
  const termsLower = interpretation.expandedTerms.map((t) => t.toLowerCase());
  const conceptsLower = interpretation.requiredConcepts.map((c) => c.toLowerCase());
  const combinedQuery = `${query} ${interpretation.expandedTerms.join(' ')} ${interpretation.requiredConcepts.join(' ')}`;

  const ranked: RankedCandidate[] = candidates
    .map((c) => {
      const profileBlob = `${c.title} ${c.skills.join(' ')} ${c.experienceSummary} ${c.projects.join(' ')} ${c.education} ${c.certifications.join(' ')}`.toLowerCase();
      const matchedTerms = new Set<string>();
      for (const skill of c.skills) {
        const sl = skill.toLowerCase();
        if (termsLower.some((t) => sl.includes(t) || t.includes(sl)) || conceptsLower.some((con) => sl.includes(con) || con.includes(sl))) {
          matchedTerms.add(skill);
        }
      }
      const cosine = cosineSimilarityStrings(profileBlob, combinedQuery);
      const conceptScore = conceptsLower.length > 0 ? (matchedTerms.size / Math.max(1, conceptsLower.length)) * 55 : matchedTerms.size * 12;
      const expBonus = c.experienceYears >= interpretation.minExperienceYears ? 12 : 0;
      const rawScore = Math.round(Math.min(99, Math.max(24, 22 + cosine * 95 + conceptScore + expBonus)));
      const missing = conceptsLower
        .filter((reqConcept) => !c.skills.some((s) => s.toLowerCase().includes(reqConcept)) && !profileBlob.includes(reqConcept))
        .map((s) => s.charAt(0).toUpperCase() + s.slice(1));

      const cluster = classifyCandidateCluster(c.skills);
      return {
        ...c,
        compatibilityScore: rawScore,
        matchingSkills: Array.from(matchedTerms),
        missingSkills: missing,
        clusterLabel: cluster.clusterName,
        matchRationale:
          matchedTerms.size > 0
            ? `Semantic match on ${Array.from(matchedTerms).slice(0, 4).join(', ')} with ${c.experienceYears} yrs experience.`
            : `Contextual cosine relevance (${Math.round(cosine * 100)}%) across projects & background.`,
      };
    })
    .sort((a, b) => b.compatibilityScore - a.compatibilityScore);

  res.json({
    candidates: ranked,
    aiMode: interpretation.aiMode,
    fallbackReason: interpretation.fallbackReason,
    interpretedTerms: Array.from(new Set([...interpretation.requiredConcepts, ...interpretation.expandedTerms.slice(0, 6)])),
  });
});

// Recruiter Interview Question Generator
app.post('/api/ai/generate-interview-pack', requireAuth, requireRole('recruiter'), async (req, res) => {
  const { role, requiredSkills } = req.body;
  if (!role?.trim()) {
    res.status(400).json({ error: 'Job role is required.' });
    return;
  }
  const skillsArray = Array.isArray(requiredSkills)
    ? requiredSkills
    : String(requiredSkills || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

  const pack = await generateRecruiterInterviewPack({
    role: role.trim(),
    requiredSkills: skillsArray,
  });
  res.json(pack);
});

// Activities Feed
app.get('/api/activities', requireAuth, (req: AuthenticatedRequest, res) => {
  const role = req.authUser?.role || 'candidate';
  const rows = (
    role === 'candidate' && req.authUser?.candidateId
      ? db.prepare('SELECT * FROM activities WHERE role = ? AND actor_id = ? ORDER BY id DESC LIMIT 10').all('candidate', req.authUser.candidateId)
      : db.prepare('SELECT * FROM activities WHERE role = ? ORDER BY id DESC LIMIT 12').all(role)
  ) as Record<string, unknown>[];

  const mapped: ActivityItem[] = rows.map((r) => ({
    id: Number(r.id),
    role: String(r.role) as ActivityItem['role'],
    actorId: Number(r.actor_id),
    description: String(r.description),
    createdAt: String(r.created_at),
  }));
  res.json(mapped);
});

// AI & Data Science Insights
app.get('/api/insights', requireAuth, (_req, res) => {
  const candidates = (db.prepare('SELECT * FROM candidates ORDER BY id ASC').all() as Record<string, unknown>[]).map(rowToCandidate);
  const jobs = (db.prepare('SELECT * FROM jobs ORDER BY id ASC').all() as Record<string, unknown>[]).map(rowToJob);

  const skillCounts = new Map<string, { jobCount: number; candidateCount: number }>();
  for (const j of jobs) {
    for (const sk of j.requiredSkills) {
      const cur = skillCounts.get(sk) ?? { jobCount: 0, candidateCount: 0 };
      cur.jobCount += 1;
      skillCounts.set(sk, cur);
    }
  }
  for (const c of candidates) {
    for (const sk of c.skills) {
      const cur = skillCounts.get(sk) ?? { jobCount: 0, candidateCount: 0 };
      cur.candidateCount += 1;
      skillCounts.set(sk, cur);
    }
  }

  const skillDemand = Array.from(skillCounts.entries())
    .map(([skill, counts]) => ({ skill, ...counts }))
    .sort((a, b) => b.jobCount - a.jobCount || b.candidateCount - a.candidateCount)
    .slice(0, 10);

  const clusterMap = new Map<
    string,
    { description: string; candidates: { id: number; name: string; title: string; experienceYears: number; topSkills: string[] }[] }
  >();
  for (const c of candidates) {
    const cl = classifyCandidateCluster(c.skills);
    const entry = clusterMap.get(cl.clusterName) ?? { description: cl.description, candidates: [] };
    entry.candidates.push({
      id: c.id,
      name: c.name,
      title: c.title,
      experienceYears: c.experienceYears,
      topSkills: c.skills.slice(0, 4),
    });
    clusterMap.set(cl.clusterName, entry);
  }
  const clusters = Array.from(clusterMap.entries()).map(([clusterName, val]) => ({
    clusterName,
    description: val.description,
    candidates: val.candidates,
  }));

  const salaryInsights = jobs.map((j) => ({
    role: j.title,
    minK: Math.round(j.salaryMin / 1000),
    avgK: Math.round((j.salaryMin + j.salaryMax) / 2000),
    maxK: Math.round(j.salaryMax / 1000),
    sampleSize: 1,
  }));

  // 8-dimensional feature projection (Python, Java, Web/JS, SQL/Data, Cloud/AWS, Containers, ML/NLP, Testing/CI)
  const dims = [
    ['python', 'fastapi', 'django'],
    ['java', 'spring boot', 'kafka'],
    ['react', 'typescript', 'javascript', 'tailwind css', 'next.js'],
    ['sql', 'postgresql', 'pandas', 'power bi', 'tableau'],
    ['aws', 'terraform', 'linux'],
    ['docker', 'kubernetes', 'microservices'],
    ['pytorch', 'tensorflow', 'scikit-learn', 'nlp', 'transformers'],
    ['git', 'ci/cd', 'rest apis', 'jest'],
  ];

  const vectors = candidates.map((c) => {
    const sLower = c.skills.map((s) => s.toLowerCase());
    const raw = dims.map((group) => {
      const hits = group.filter((g) => sLower.some((s) => s.includes(g))).length;
      return Number(Math.min(1, hits / 2).toFixed(2));
    });
    const norm = Math.sqrt(raw.reduce((sum, v) => sum + v * v, 0)) || 1;
    return {
      candidate: c,
      vector: raw.map((v) => Number((v / norm).toFixed(2))),
    };
  });

  const embeddingSamples = vectors.map((item) => {
    let bestName = '';
    let bestSim = -1;
    for (const other of vectors) {
      if (other.candidate.id === item.candidate.id) continue;
      const dot = item.vector.reduce((sum, val, idx) => sum + val * other.vector[idx], 0);
      if (dot > bestSim) {
        bestSim = dot;
        bestName = other.candidate.name;
      }
    }
    return {
      candidateId: item.candidate.id,
      candidateName: item.candidate.name,
      vectorPreview: item.vector,
      nearestNeighborName: bestName || 'N/A',
      cosineSimilarity: Number(Math.max(0, bestSim).toFixed(2)),
    };
  });

  const payload: AIInsightsPayload = {
    skillDemand,
    clusters,
    salaryInsights,
    embeddingSamples,
  };
  res.json(payload);
});

async function startServer() {
  const PORT = 3000;
  const distPath = path.resolve(process.cwd(), 'dist');
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(distPath);

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NexHire server listening on http://localhost:${PORT}`);
  });
}

startServer();
