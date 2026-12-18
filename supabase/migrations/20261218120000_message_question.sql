-- question is the type of clarifying question an assistant row asked, null on
-- every other row. The gateway sends it back with the row in the agent's
-- history, where the agent counts the questions asked in a row and the types
-- already used.
--
-- No check constraint: the agent owns the list of types, and a type it later
-- retires must still load from rows that hold it.
alter table messages add column question text;
