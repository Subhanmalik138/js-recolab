'use strict';

const { RatingStore } = require('./dataset');
const { mulberry32 } = require('./rng');

/**
 * Deterministic demo catalogue: 24 films across four genres and 40 users
 * with a favourite genre each. Enough structure for every model to show
 * its character — CF finds genre twins, content matches tags, MF learns
 * the latent genre axes — without shipping a data file.
 */
const FILMS = [
  ['dune', 'Dune', 'sci-fi desert planet epic'],
  ['alien', 'Alien', 'sci-fi space horror creature'],
  ['arrival', 'Arrival', 'sci-fi language first-contact'],
  ['blade-runner', 'Blade Runner', 'sci-fi noir android future'],
  ['interstellar', 'Interstellar', 'sci-fi space time gravity'],
  ['matrix', 'The Matrix', 'sci-fi simulation hacker action'],
  ['notebook', 'The Notebook', 'romance love letters summer'],
  ['titanic', 'Titanic', 'romance ship love tragedy'],
  ['amelie', 'Amelie', 'romance paris whimsical love'],
  ['casablanca', 'Casablanca', 'romance war love classic'],
  ['pride', 'Pride and Prejudice', 'romance period manners love'],
  ['lalaland', 'La La Land', 'romance musical dreams love'],
  ['se7en', 'Se7en', 'crime detective serial-killer dark'],
  ['zodiac', 'Zodiac', 'crime detective investigation'],
  ['godfather', 'The Godfather', 'crime mafia family saga'],
  ['heat', 'Heat', 'crime heist detective los-angeles'],
  ['chinatown', 'Chinatown', 'crime noir detective mystery'],
  ['fargo', 'Fargo', 'crime snow kidnapping dark-comedy'],
  ['superbad', 'Superbad', 'comedy teen party friendship'],
  ['groundhog', 'Groundhog Day', 'comedy time-loop romance'],
  ['airplane', 'Airplane!', 'comedy parody slapstick'],
  ['hotfuzz', 'Hot Fuzz', 'comedy police village action'],
  ['bridesmaids', 'Bridesmaids', 'comedy wedding friendship'],
  ['anchorman', 'Anchorman', 'comedy news absurd rivalry'],
];

function demoStore(seed = 42) {
  const rand = mulberry32(seed);
  const store = new RatingStore();
  FILMS.forEach(([id, title, tags], i) => store.addItem(id, { title, tags, genre: Math.floor(i / 6) }));
  for (let u = 0; u < 40; u++) {
    const favourite = u % 4;
    const generosity = rand() * 0.8 - 0.4;
    FILMS.forEach(([id], i) => {
      if (rand() < 0.35) return;
      const genre = Math.floor(i / 6);
      const base = genre === favourite ? 4.6 : genre === (favourite + 1) % 4 ? 3.2 : 2.1;
      const rating = Math.round(Math.min(5, Math.max(1, base + generosity + (rand() - 0.5))));
      store.addRating('user' + (u + 1), id, rating);
    });
  }
  return store;
}

module.exports = { demoStore, FILMS };
