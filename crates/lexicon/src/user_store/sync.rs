//! Privacy-safe `.chimesync` snapshot export and idempotent, tombstone-aware incremental merge.

use rusqlite::params;

use super::{
    UserHabit, UserStore, UserSyncAppAffinity, UserSyncBigram, UserSyncHabit, UserSyncImportReport,
    UserSyncNegativeFeedback, UserSyncSnapshot,
};
use crate::PairKey;

impl UserStore {
    /// Exports a portable, privacy-safe [`UserSyncSnapshot`] containing only learned language
    /// habits, bigrams, app affinities, and negative overrides (never raw logs or audio).
    #[must_use]
    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        let mut habits: Vec<UserSyncHabit> = self
            .habits
            .iter()
            .map(|(PairKey(reading, surface), h)| UserSyncHabit {
                reading: reading.clone(),
                surface: surface.clone(),
                weight: h.weight,
                last_used_secs: h.last_used_epoch_secs,
                commit_count: h.commit_count,
            })
            .collect();
        habits.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut user_bigrams: Vec<UserSyncBigram> = self
            .user_bigrams
            .iter()
            .flat_map(|(prev, nexts)| {
                nexts.iter().map(move |(next, count, ts)| UserSyncBigram {
                    prev_surface: prev.clone(),
                    next_surface: next.clone(),
                    count: *count,
                    last_used_secs: *ts,
                })
            })
            .collect();
        user_bigrams.sort_by(|a, b| {
            a.prev_surface
                .cmp(&b.prev_surface)
                .then_with(|| a.next_surface.cmp(&b.next_surface))
        });

        let mut app_affinity: Vec<UserSyncAppAffinity> = self
            .app_affinity
            .iter()
            .map(|(PairKey(app, surface), count)| UserSyncAppAffinity {
                app_bundle_id: app.clone(),
                surface: surface.clone(),
                count: *count,
            })
            .collect();
        app_affinity.sort_by(|a, b| {
            a.app_bundle_id
                .cmp(&b.app_bundle_id)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut negative_feedback: Vec<UserSyncNegativeFeedback> = self
            .negative_overrides
            .iter()
            .flat_map(|(r, list)| {
                list.iter()
                    .map(move |(rej, pref, count)| UserSyncNegativeFeedback {
                        reading: r.clone(),
                        rejected_surface: rej.clone(),
                        preferred_surface: pref.clone(),
                        count: *count,
                    })
            })
            .collect();
        negative_feedback.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.rejected_surface.cmp(&b.rejected_surface))
                .then_with(|| a.preferred_surface.cmp(&b.preferred_surface))
        });

        let exported_at_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        UserSyncSnapshot {
            version: 1,
            exported_at_secs,
            cleared_before_epoch: self.cleared_before_epoch,
            habits,
            user_bigrams,
            app_affinity,
            negative_feedback,
        }
    }

    /// Performs an idempotent, lossless incremental merge of a `.chimesync` [`UserSyncSnapshot`]
    /// into both RAM indexes and `SQLite` WAL storage using element-wise `max` semantics so
    /// repeated `AirDrop` or iCloud syncs between Mac and iPhone never double-count frequencies
    /// and never resurrect habits cleared before `cleared_before_epoch`.
    ///
    /// # Errors
    ///
    /// Returns a [`rusqlite::Error`] if the backing `SQLite` transaction fails.
    pub fn import_sync_snapshot(
        &mut self,
        snapshot: UserSyncSnapshot,
    ) -> rusqlite::Result<UserSyncImportReport> {
        let local_cleared_before = self.cleared_before_epoch;
        let effective_clear = local_cleared_before.max(snapshot.cleared_before_epoch);

        if let Some(conn) = &self.conn {
            conn.execute_batch("BEGIN IMMEDIATE;")?;
        }

        let merge_result: rusqlite::Result<(usize, usize, usize, usize)> = (|| {
            if effective_clear > local_cleared_before {
                self.apply_sync_clear_watermark(effective_clear)?;
            }
            let habits_merged = self.merge_sync_habits(snapshot.habits, effective_clear)?;
            let bigrams_merged = self.merge_sync_bigrams(snapshot.user_bigrams, effective_clear)?;
            let app_affinity_merged = self.merge_sync_app_affinity(snapshot.app_affinity)?;
            let negative_feedback_merged =
                self.merge_sync_negative_feedback(snapshot.negative_feedback)?;
            Ok((
                habits_merged,
                bigrams_merged,
                app_affinity_merged,
                negative_feedback_merged,
            ))
        })();

        if let Some(conn) = &self.conn {
            if merge_result.is_ok() {
                conn.execute_batch("COMMIT;")?;
            } else {
                let _ = conn.execute_batch("ROLLBACK;");
                // Re-sync RAM from SQLite so partial failure never leaves RAM ahead of disk.
                let _ = self.reload_from_db();
            }
        }
        let (habits_merged, bigrams_merged, app_affinity_merged, negative_feedback_merged) =
            merge_result?;

        Ok(UserSyncImportReport {
            habits_merged,
            bigrams_merged,
            app_affinity_merged,
            negative_feedback_merged,
            total_habits: self.habits.len(),
        })
    }

    fn apply_sync_clear_watermark(&mut self, effective_clear: u64) -> rusqlite::Result<()> {
        self.cleared_before_epoch = effective_clear;
        let before_len = self.habits.len();
        self.habits
            .retain(|_, habit| habit.last_used_epoch_secs >= effective_clear);
        if self.habits.len() != before_len {
            self.rebuild_custom_phrase_index();
        }
        self.user_bigrams.retain(|_, list| {
            list.retain(|(_, _, ts)| *ts >= effective_clear);
            !list.is_empty()
        });
        if let Some(conn) = &self.conn {
            Self::persist_cleared_before(conn, effective_clear)?;
            let cutoff = i64::try_from(effective_clear).unwrap_or(i64::MAX);
            conn.prepare_cached("DELETE FROM user_habits WHERE last_used_secs < ?1")?
                .execute(params![cutoff])?;
            conn.prepare_cached("DELETE FROM user_bigrams WHERE last_used_secs < ?1")?
                .execute(params![cutoff])?;
        }
        Ok(())
    }

    fn merge_sync_habits(
        &mut self,
        habits: Vec<UserSyncHabit>,
        effective_clear: u64,
    ) -> rusqlite::Result<usize> {
        let mut merged_count = 0usize;
        for h in habits {
            if h.reading.is_empty()
                || h.surface.is_empty()
                || !h.weight.is_finite()
                || h.last_used_secs < effective_clear
            {
                continue;
            }
            let weight = h.weight.clamp(0.0, 20.0);
            let count = h.commit_count.max(1);
            let key = PairKey(h.reading.clone(), h.surface.clone());
            let merged = match self.habits.get(&key) {
                Some(existing) => UserHabit {
                    weight: existing.weight.max(weight),
                    last_used_epoch_secs: existing.last_used_epoch_secs.max(h.last_used_secs),
                    commit_count: existing.commit_count.max(count),
                },
                None => UserHabit {
                    weight,
                    last_used_epoch_secs: h.last_used_secs,
                    commit_count: count,
                },
            };
            self.index_custom_phrase(&h.reading, &h.surface, merged.weight);
            self.habits.insert(key, merged.clone());
            if let Some(conn) = &self.conn {
                conn.prepare_cached(
                    "INSERT INTO user_habits (reading, surface, weight, last_used_secs, \
                     commit_count)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(reading, surface) DO UPDATE SET
                       weight = MAX(weight, excluded.weight),
                       last_used_secs = MAX(last_used_secs, excluded.last_used_secs),
                       commit_count = MAX(commit_count, excluded.commit_count)",
                )?
                .execute(params![
                    h.reading,
                    h.surface,
                    merged.weight,
                    merged.last_used_epoch_secs.cast_signed(),
                    merged.commit_count.cast_signed(),
                ])?;
            }
            merged_count += 1;
        }
        Ok(merged_count)
    }

    fn merge_sync_bigrams(
        &mut self,
        bigrams: Vec<UserSyncBigram>,
        effective_clear: u64,
    ) -> rusqlite::Result<usize> {
        let mut merged_count = 0usize;
        for b in bigrams {
            if b.prev_surface.is_empty()
                || b.next_surface.is_empty()
                || b.count == 0
                || b.last_used_secs < effective_clear
            {
                continue;
            }
            let list = self.user_bigrams.entry(b.prev_surface.clone()).or_default();
            let (entry_count, entry_ts) =
                if let Some(existing) = list.iter_mut().find(|(n, _, _)| *n == b.next_surface) {
                    existing.1 = existing.1.max(b.count);
                    existing.2 = existing.2.max(b.last_used_secs);
                    (existing.1, existing.2)
                } else {
                    list.push((b.next_surface.clone(), b.count, b.last_used_secs));
                    (b.count, b.last_used_secs)
                };
            if let Some(conn) = &self.conn {
                conn.prepare_cached(
                    "INSERT INTO user_bigrams (prev_surface, next_surface, count, last_used_secs)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(prev_surface, next_surface) DO UPDATE SET
                       count = MAX(count, excluded.count),
                       last_used_secs = MAX(last_used_secs, excluded.last_used_secs)",
                )?
                .execute(params![
                    b.prev_surface,
                    b.next_surface,
                    entry_count,
                    entry_ts.cast_signed()
                ])?;
            }
            merged_count += 1;
        }
        for list in self.user_bigrams.values_mut() {
            list.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| y.2.cmp(&x.2)));
        }
        Ok(merged_count)
    }

    fn merge_sync_app_affinity(
        &mut self,
        affinities: Vec<UserSyncAppAffinity>,
    ) -> rusqlite::Result<usize> {
        let mut merged_count = 0usize;
        for a in affinities {
            if a.app_bundle_id.is_empty() || a.surface.is_empty() || a.count == 0 {
                continue;
            }
            let key = PairKey(a.app_bundle_id.clone(), a.surface.clone());
            let entry = self.app_affinity.entry(key).or_insert(0);
            *entry = (*entry).max(a.count);
            let count = *entry;
            if let Some(conn) = &self.conn {
                conn.prepare_cached(
                    "INSERT INTO app_affinity (app_bundle_id, surface, count)
                     VALUES (?1, ?2, ?3)
                     ON CONFLICT(app_bundle_id, surface) DO UPDATE SET
                       count = MAX(count, excluded.count)",
                )?
                .execute(params![a.app_bundle_id, a.surface, count])?;
            }
            merged_count += 1;
        }
        Ok(merged_count)
    }

    fn merge_sync_negative_feedback(
        &mut self,
        entries: Vec<UserSyncNegativeFeedback>,
    ) -> rusqlite::Result<usize> {
        let mut merged_count = 0usize;
        for nf in entries {
            if nf.reading.is_empty()
                || nf.rejected_surface.is_empty()
                || nf.preferred_surface.is_empty()
                || nf.count == 0
            {
                continue;
            }
            let count = self.upsert_negative_override_ram(
                &nf.reading,
                &nf.rejected_surface,
                &nf.preferred_surface,
                nf.count,
                false,
            );
            if let Some(conn) = &self.conn {
                conn.prepare_cached(
                    "INSERT INTO negative_feedback (reading, rejected_surface, preferred_surface, \
                     count)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(reading, rejected_surface, preferred_surface) DO UPDATE SET
                       count = MAX(count, excluded.count)",
                )?
                .execute(params![
                    nf.reading,
                    nf.rejected_surface,
                    nf.preferred_surface,
                    count,
                ])?;
            }
            merged_count += 1;
        }
        Ok(merged_count)
    }
}
