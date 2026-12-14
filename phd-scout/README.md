# phd-scout

> **Standalone repo:** [github.com/jacksampiere/phd-scout](https://github.com/jacksampiere/phd-scout).
> This directory is only a pointer; the code lives there.

A scheduled agent that scouts PhD openings and research labs that fit a specific research
direction, and emails a daily digest of the matches.

## How it works
- **Fetch:** one fetcher per job board pulls new listings into a common format. The boards
  include EURAXESS, jobs.ac.uk, Nature Careers, ETH Zurich, ELLIS, Inria and
  AcademicTransfer. Boards blocked by Cloudflare become manual-check links in the digest.
- **Dedupe:** a `seen.json` state file is kept in the GitHub Actions cache. A listing counts
  as seen only once it has a final outcome; failed scoring is retried up to 3 times.
- **Score:** Claude (Haiku, low effort) scores each new listing against a private rubric in
  `profile.md` and returns structured JSON (domain fit, location, position type, a short
  justification). Whether a listing appears in the digest is decided in code, not by the
  model.
- **Report:** results go out by email over Gmail SMTP. Every digest has a "Source health"
  section, so a broken or empty board shows up instead of failing silently.

Runs on a GitHub Actions cron with no server. Each stage has its own debug flag
(`--dry-run`, `--score`, `--preview`, `--send-test`).