import benignNewsletter from '../samples/01_benign_newsletter.eml?raw';
import ambiguousPortal from '../samples/02_ambiguous_portal.eml?raw';
import becNoLink from '../samples/03_bec_no_link.eml?raw';
import highRiskPhish from '../samples/04_high_risk_phish.eml?raw';

export interface SampleEml {
  id: string;
  filename: string;
  title: string;
  expectedStatus: string;
  content: string;
}

/**
 * Harmless local test samples using RFC 2606 example.com.
 * expectedStatus documents what we expect from the current stub gateway;
 * UI logic never forces a sample to match its expectation.
 */
export const SAMPLE_EMLS: SampleEml[] = [
  {
    id: 'benign',
    filename: '01_benign_newsletter.eml',
    title: 'Benign newsletter',
    expectedStatus: 'pass',
    content: benignNewsletter,
  },
  {
    id: 'ambiguous',
    filename: '02_ambiguous_portal.eml',
    title: 'Ambiguous login notice',
    expectedStatus: 'ambiguous',
    content: ambiguousPortal,
  },
  {
    id: 'bec',
    filename: '03_bec_no_link.eml',
    title: 'Zero-link wire request',
    expectedStatus: 'flag',
    content: becNoLink,
  },
  {
    id: 'high-risk',
    filename: '04_high_risk_phish.eml',
    title: 'High-risk credential lure',
    expectedStatus: 'block',
    content: highRiskPhish,
  },
];
