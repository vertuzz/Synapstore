# Daily database backup

These Linux examples assume the server unit is synapstore.service, the database
is /var/lib/synapstore/memory.redb, and a restricted synbackup group already
exists. Install as root after checking the paths.

    install -m755 deploy/synapstore-backup /usr/local/sbin/
    install -m644 deploy/synapstore-backup.{service,timer} /etc/systemd/system/
    install -d -m750 -g synbackup /var/backups/synapstore
    systemctl daemon-reload
    systemctl enable --now synapstore-backup.timer
    systemctl start synapstore-backup.service

The timer runs daily at 03:45 Europe/Amsterdam. Stop scheduling with
`systemctl disable --now synapstore-backup.timer`. The service briefly stops
an active database for the copy, restarts it, decompresses a test copy,
compares it byte for byte and opens it with SynapStore. Automatic files older
than 30 days expire after a successful archive. The latest raw file supports
legacy pull clients. Preexisting raw files without gzip copies expire by age.
Manual snapshots named outside the timestamp pattern are unaffected.
Compression does not encrypt data. Keep off-host copies separately.

To restore, decompress the selected .redb.gz to a private staging file with
gzip -dc. Inspect a disposable duplicate with synapstore stats. Save the current
database before replacing it. Stop synapstore.service, install the staged raw
file with owner synapstore and mode 0600, restart and verify /healthz.
Reconcile external cursors and the review database with the restored snapshot.
